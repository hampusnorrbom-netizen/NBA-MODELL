"""SQLite-lagring för matchloggar, odds-snapshots och lagda spel."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Iterable

import pandas as pd

from .config import DB_PATH

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS player_game_logs (
    game_id TEXT NOT NULL,
    player_id INTEGER NOT NULL,
    player_name TEXT NOT NULL,
    team_abbr TEXT NOT NULL,
    opp_abbr TEXT NOT NULL,
    game_date TEXT NOT NULL,
    season TEXT NOT NULL,
    is_home INTEGER NOT NULL,
    wl TEXT,
    min REAL NOT NULL,
    pts REAL NOT NULL,
    reb REAL NOT NULL,
    ast REAL NOT NULL,
    fga REAL DEFAULT 0,
    fta REAL DEFAULT 0,
    oreb REAL DEFAULT 0,
    dreb REAL DEFAULT 0,
    tov REAL DEFAULT 0,
    fg3m REAL DEFAULT 0,
    PRIMARY KEY (game_id, player_id)
);

CREATE INDEX IF NOT EXISTS idx_pgl_player_date ON player_game_logs (player_id, game_date);
CREATE INDEX IF NOT EXISTS idx_pgl_name_date ON player_game_logs (player_name, game_date);
CREATE INDEX IF NOT EXISTS idx_pgl_season_date ON player_game_logs (season, game_date);

CREATE TABLE IF NOT EXISTS odds_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    captured_at TEXT NOT NULL,
    game_date TEXT,
    event_label TEXT,
    player_name TEXT NOT NULL,
    market TEXT NOT NULL,
    line REAL NOT NULL,
    bookmaker TEXT NOT NULL,
    over_odds REAL,
    under_odds REAL,
    source TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_odds_player_market ON odds_snapshots (player_name, market, captured_at);

CREATE TABLE IF NOT EXISTS tracked_bets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    placed_at TEXT NOT NULL,
    game_date TEXT NOT NULL,
    player_name TEXT NOT NULL,
    market TEXT NOT NULL,
    side TEXT NOT NULL,
    line REAL NOT NULL,
    bookmaker TEXT NOT NULL,
    odds REAL NOT NULL,
    model_prob REAL,
    fair_odds REAL,
    ev_pct REAL,
    stake REAL NOT NULL,
    closing_odds REAL,
    actual_stat REAL,
    result TEXT DEFAULT 'pending',
    profit REAL
);

CREATE TABLE IF NOT EXISTS player_profiles (
    player_id INTEGER PRIMARY KEY,
    player_name TEXT NOT NULL,
    team_abbr TEXT,
    position_raw TEXT,
    pos_group TEXT NOT NULL,
    updated_at TEXT
);
"""


def connect(db_path: Path | str = DB_PATH) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.executescript(SCHEMA_SQL)
    return conn


def upsert_game_logs(df: pd.DataFrame, db_path: Path | str = DB_PATH) -> int:
    if df.empty:
        return 0
    required = [
        "game_id",
        "player_id",
        "player_name",
        "team_abbr",
        "opp_abbr",
        "game_date",
        "season",
        "is_home",
        "wl",
        "min",
        "pts",
        "reb",
        "ast",
        "fga",
        "fta",
        "oreb",
        "dreb",
        "tov",
        "fg3m",
    ]
    data = df.copy()
    for col in required:
        if col not in data.columns:
            data[col] = 0 if col != "wl" else ""
    data["game_date"] = pd.to_datetime(data["game_date"]).dt.strftime("%Y-%m-%d")
    rows = data[required].itertuples(index=False, name=None)
    sql = f"""
    INSERT OR REPLACE INTO player_game_logs ({", ".join(required)})
    VALUES ({", ".join("?" for _ in required)})
    """
    with connect(db_path) as conn:
        conn.executemany(sql, rows)
        conn.commit()
    return len(data)


def load_game_logs(
    db_path: Path | str = DB_PATH,
    seasons: Iterable[str] | None = None,
) -> pd.DataFrame:
    with connect(db_path) as conn:
        if seasons:
            seasons_list = list(seasons)
            placeholders = ", ".join("?" for _ in seasons_list)
            query = f"SELECT * FROM player_game_logs WHERE season IN ({placeholders}) ORDER BY game_date, game_id, player_id"
            df = pd.read_sql_query(query, conn, params=seasons_list)
        else:
            df = pd.read_sql_query(
                "SELECT * FROM player_game_logs ORDER BY game_date, game_id, player_id",
                conn,
            )
    if not df.empty:
        df["game_date"] = pd.to_datetime(df["game_date"])
    return df


def save_odds_snapshots(rows: list[dict], db_path: Path | str = DB_PATH) -> int:
    if not rows:
        return 0
    cols = [
        "captured_at",
        "game_date",
        "event_label",
        "player_name",
        "market",
        "line",
        "bookmaker",
        "over_odds",
        "under_odds",
        "source",
    ]
    sql = f"INSERT INTO odds_snapshots ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})"
    with connect(db_path) as conn:
        conn.executemany(sql, [[r.get(c) for c in cols] for r in rows])
        conn.commit()
    return len(rows)


def insert_bet(bet: dict, db_path: Path | str = DB_PATH) -> int:
    cols = [
        "placed_at",
        "game_date",
        "player_name",
        "market",
        "side",
        "line",
        "bookmaker",
        "odds",
        "model_prob",
        "fair_odds",
        "ev_pct",
        "stake",
        "closing_odds",
        "actual_stat",
        "result",
        "profit",
    ]
    sql = f"INSERT INTO tracked_bets ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})"
    with connect(db_path) as conn:
        cur = conn.execute(sql, [bet.get(c) for c in cols])
        conn.commit()
        return int(cur.lastrowid)


def settle_bet(
    bet_id: int,
    actual_stat: float,
    closing_odds: float | None = None,
    db_path: Path | str = DB_PATH,
) -> dict:
    with connect(db_path) as conn:
        row = conn.execute("SELECT * FROM tracked_bets WHERE id = ?", (bet_id,)).fetchone()
        if row is None:
            raise ValueError(f"Hittade inget spel med id={bet_id}")
        line = float(row["line"])
        side = str(row["side"]).lower()
        odds = float(row["odds"])
        stake = float(row["stake"])

        if actual_stat == line:
            result, profit = "push", 0.0
        elif (side == "over" and actual_stat > line) or (side == "under" and actual_stat < line):
            result, profit = "win", round(stake * (odds - 1.0), 2)
        else:
            result, profit = "loss", round(-stake, 2)

        new_closing = closing_odds if closing_odds is not None else row["closing_odds"]
        conn.execute(
            """
            UPDATE tracked_bets
            SET actual_stat = ?, closing_odds = ?, result = ?, profit = ?
            WHERE id = ?
            """,
            (actual_stat, new_closing, result, profit, bet_id),
        )
        conn.commit()
        updated = dict(conn.execute("SELECT * FROM tracked_bets WHERE id = ?", (bet_id,)).fetchone())
    return updated


def load_tracked_bets(db_path: Path | str = DB_PATH) -> pd.DataFrame:
    with connect(db_path) as conn:
        return pd.read_sql_query("SELECT * FROM tracked_bets ORDER BY placed_at DESC, id DESC", conn)


def delete_bet(bet_id: int, db_path: Path | str = DB_PATH) -> bool:
    with connect(db_path) as conn:
        cur = conn.execute("DELETE FROM tracked_bets WHERE id = ?", (bet_id,))
        conn.commit()
        return cur.rowcount > 0


def void_bet(bet_id: int, db_path: Path | str = DB_PATH) -> dict:
    with connect(db_path) as conn:
        row = conn.execute("SELECT * FROM tracked_bets WHERE id = ?", (bet_id,)).fetchone()
        if row is None:
            raise ValueError(f"Hittade inget spel med id={bet_id}")
        conn.execute(
            "UPDATE tracked_bets SET actual_stat = NULL, result = 'void', profit = 0.0 WHERE id = ?",
            (bet_id,),
        )
        conn.commit()
        return dict(conn.execute("SELECT * FROM tracked_bets WHERE id = ?", (bet_id,)).fetchone())


def reset_bet(bet_id: int, db_path: Path | str = DB_PATH) -> dict:
    """Sätter ett spel tillbaka till väntande (t.ex. om det rättats mot fel match)."""
    with connect(db_path) as conn:
        row = conn.execute("SELECT * FROM tracked_bets WHERE id = ?", (bet_id,)).fetchone()
        if row is None:
            raise ValueError(f"Hittade inget spel med id={bet_id}")
        conn.execute(
            "UPDATE tracked_bets SET actual_stat = NULL, result = 'pending', profit = NULL WHERE id = ?",
            (bet_id,),
        )
        conn.commit()
        return dict(conn.execute("SELECT * FROM tracked_bets WHERE id = ?", (bet_id,)).fetchone())


def upsert_player_profiles(df: pd.DataFrame, db_path: Path | str = DB_PATH) -> int:
    if df.empty:
        return 0
    cols = ["player_id", "player_name", "team_abbr", "position_raw", "pos_group", "updated_at"]
    data = df.copy()
    for c in cols:
        if c not in data.columns:
            data[c] = ""
    rows = data[cols].itertuples(index=False, name=None)
    sql = f"""
    INSERT OR REPLACE INTO player_profiles ({", ".join(cols)})
    VALUES ({", ".join("?" for _ in cols)})
    """
    with connect(db_path) as conn:
        conn.executemany(sql, rows)
        conn.commit()
    return len(data)


def load_player_profiles(db_path: Path | str = DB_PATH) -> pd.DataFrame:
    with connect(db_path) as conn:
        return pd.read_sql_query("SELECT * FROM player_profiles ORDER BY player_name", conn)


def load_player_pos_map(db_path: Path | str = DB_PATH) -> dict[int, str]:
    df = load_player_profiles(db_path=db_path)
    if df.empty:
        return {}
    return {int(r["player_id"]): str(r["pos_group"]) for _, r in df.iterrows()}
