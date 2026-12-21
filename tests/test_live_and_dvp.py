"""Tester för DvP (positionsspecifikt försvar), skade-bumps, Kambi Unibet SE-mappning & webb-API."""

from __future__ import annotations

import pandas as pd

from nba_modell.data_fetcher import generate_demo_game_logs, generate_demo_profiles, normalize_pos_group
from nba_modell.features import compute_defense_vs_position
from nba_modell.live_context import estimate_absence_adjustment, normalize_espn_team_abbr
from nba_modell.odds_sources import KAMBI_PLAYER_PROP_MAP


def test_position_normalization_and_dvp_no_leakage():
    assert normalize_pos_group("G-F") == "G"
    assert normalize_pos_group("C-F") == "C"
    assert normalize_pos_group("F-G") == "F"
    assert normalize_espn_team_abbr("WSH") == "WAS"
    assert normalize_espn_team_abbr("GS") == "GSW"
    assert normalize_espn_team_abbr("UTAH") == "UTA"

    logs = generate_demo_game_logs(seed=15, n_games_per_team=25)
    logs["game_date"] = pd.to_datetime(logs["game_date"])
    profiles = generate_demo_profiles()
    pos_map = {int(r["player_id"]): str(r["pos_group"]) for _, r in profiles.iterrows()}

    cutoff = logs["game_date"].max() - pd.Timedelta(days=5)
    dvp_clean = compute_defense_vs_position(logs, pos_map=pos_map, as_of_date=cutoff)
    assert not dvp_clean.empty
    assert ("PHX", "C") in dvp_clean.index

    logs_tampered = logs.copy()
    logs_tampered.loc[logs_tampered["game_date"] >= cutoff, ["pts", "reb", "ast"]] = 999.0
    dvp_tampered = compute_defense_vs_position(logs_tampered, pos_map=pos_map, as_of_date=cutoff)
    pd.testing.assert_frame_equal(dvp_clean, dvp_tampered)


def test_absence_adjustment_gives_positive_bump():
    logs = generate_demo_game_logs(seed=21, n_games_per_team=25)
    logs["game_date"] = pd.to_datetime(logs["game_date"])
    cutoff = logs["game_date"].max() + pd.Timedelta(days=1)

    adj = estimate_absence_adjustment(
        game_logs=logs,
        player_name="Jayson Tatum",
        team_abbr="BOS",
        absent_teammates=["Jaylen Brown"],
        as_of_date=cutoff,
    )
    assert adj.minutes_bump > 0.0
    assert adj.pts_mult > 1.0
    assert len(adj.notes) == 1
    assert "Jaylen Brown" in adj.notes[0]


def test_kambi_prop_map_covers_all_7_markets():
    assert set(KAMBI_PLAYER_PROP_MAP.values()) == {"PTS", "REB", "AST", "PRA", "PR", "PA", "RA"}


def test_web_app_endpoints(tmp_path):
    from fastapi.testclient import TestClient

    from nba_modell.db import upsert_game_logs, upsert_player_profiles
    from nba_modell.web import create_app

    db_path = tmp_path / "web_test.db"
    upsert_game_logs(generate_demo_game_logs(seed=3, n_games_per_team=20), db_path=db_path)
    upsert_player_profiles(generate_demo_profiles(), db_path=db_path)

    client = TestClient(create_app(db_path=db_path))
    st = client.get("/api/status")
    assert st.status_code == 200
    assert st.json()["positions_cached"] == 16
    assert st.json()["unibet_se_live_enabled"] is True

    proj = client.post(
        "/api/project",
        json={
            "player_name": "Nikola Jokic",
            "opp_abbr": "PHX",
            "is_home": 1,
            "absent_teammates": ["Jamal Murray"],
            "market": "PRA",
            "line": 48.5,
            "book_odds": {"Betsson": 1.95, "Unibet": 1.88},
            "side": "over",
            "n_sims": 2000,
        },
    )
    assert proj.status_code == 200
    body = proj.json()
    assert body["pos_group"] == "C"
    assert len(body["injury_notes"]) == 1
    assert body["ev_calc"]["books"][0]["bookmaker"] == "Betsson"
    assert client.get("/health").status_code == 200


def test_optional_app_password(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from nba_modell.web import create_app

    monkeypatch.setenv("APP_PASSWORD", "hemligt123")
    client = TestClient(create_app(db_path=tmp_path / "pw.db"))
    assert client.get("/health").status_code == 200
    assert client.get("/api/status").status_code == 401
    assert client.get("/api/status", auth=("vän", "fel")).status_code == 401
    assert client.get("/api/status", auth=("vän", "hemligt123")).status_code == 200
