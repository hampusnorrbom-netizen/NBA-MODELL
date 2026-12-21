"""Tester för CSV-import, matchup-resolution, backtest och DB-rättningslogik."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from nba_modell.backtest import run_walk_forward_backtest
from nba_modell.data_fetcher import generate_demo_game_logs
from nba_modell.db import insert_bet, settle_bet
from nba_modell.odds_sources import load_odds_csv, resolve_matchup_from_logs, write_sample_odds_csv


def test_csv_roundtrip_and_aliases(tmp_path: Path):
    csv_path = tmp_path / "odds.csv"
    write_sample_odds_csv(csv_path, game_date="2026-12-21")
    df = load_odds_csv(csv_path)
    assert len(df) == 10
    assert set(df["bookmaker"].unique()) == {"bet365", "betsson", "unibet", "betmgm"}
    assert {"PTS", "REB", "AST", "PRA", "PR", "PA"}.issubset(set(df["market"].unique()))


def test_resolve_matchup_from_logs():
    logs = generate_demo_game_logs(seed=1, n_games_per_team=10)
    odds = pd.DataFrame(
        [
            {"player_name": "Nikola Jokic", "home_team_abbr": "BOS", "away_team_abbr": "DEN", "opp_abbr": "DEN", "is_home": 1},
            {"player_name": "Jayson Tatum", "home_team_abbr": "BOS", "away_team_abbr": "DEN", "opp_abbr": "DEN", "is_home": 1},
        ]
    )
    resolved = resolve_matchup_from_logs(odds, logs)
    assert resolved.iloc[0]["opp_abbr"] == "BOS"
    assert resolved.iloc[0]["is_home"] == 0
    assert resolved.iloc[1]["opp_abbr"] == "DEN"
    assert resolved.iloc[1]["is_home"] == 1


def test_walk_forward_backtest_runs_and_covers_all_markets():
    logs = generate_demo_game_logs(seed=9, n_games_per_team=25)
    detail, metrics = run_walk_forward_backtest(
        logs,
        min_player_games=6,
        max_eval_dates=6,
        max_players_per_date=16,
        n_sims=800,
    )
    assert not detail.empty
    assert [m.market for m in metrics] == ["PTS", "REB", "AST", "PRA", "PR", "PA", "RA"]
    for m in metrics:
        assert m.mae >= 0.0
        assert 0.0 <= m.brier_score <= 1.0
        assert m.log_loss > 0.0


def test_bet_tracking_and_settlement(tmp_path: Path):
    db_path = tmp_path / "test.db"
    bet_id = insert_bet(
        {
            "placed_at": "2026-12-21T15:00:00Z",
            "game_date": "2026-12-21",
            "player_name": "Nikola Jokic",
            "market": "PRA",
            "side": "over",
            "line": 49.5,
            "bookmaker": "betsson",
            "odds": 1.95,
            "model_prob": 0.56,
            "fair_odds": 1.79,
            "ev_pct": 0.092,
            "stake": 250.0,
            "result": "pending",
        },
        db_path=db_path,
    )
    settled = settle_bet(bet_id, actual_stat=52.0, closing_odds=1.84, db_path=db_path)
    assert settled["result"] == "win"
    assert settled["profit"] == 237.5
    assert settled["closing_odds"] == 1.84
