"""Tester för korrelerad Monte Carlo-modell och läckagefria features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from nba_modell.data_fetcher import generate_demo_game_logs
from nba_modell.features import build_player_history_summary, compute_team_context
from nba_modell.model import project_player


def test_combo_means_and_positive_correlation():
    logs = generate_demo_game_logs(seed=7, n_games_per_team=30)
    logs["game_date"] = pd.to_datetime(logs["game_date"])
    target_date = logs["game_date"].max() + pd.Timedelta(days=1)

    proj = project_player(logs, "Nikola Jokic", opp_abbr="PHX", game_date=target_date, is_home=1, n_sims=8000, seed=123)
    assert proj is not None

    # Exakta komboidentiteter i simuleringen
    assert np.allclose(proj.samples["PRA"], proj.samples["PTS"] + proj.samples["REB"] + proj.samples["AST"])
    assert np.allclose(proj.samples["PR"], proj.samples["PTS"] + proj.samples["REB"])
    assert np.allclose(proj.samples["PA"], proj.samples["PTS"] + proj.samples["AST"])
    assert np.allclose(proj.samples["RA"], proj.samples["REB"] + proj.samples["AST"])

    # Korrelerad PRA-varians ska vara strikt större än summan av individuella varianser
    sum_var = np.var(proj.samples["PTS"]) + np.var(proj.samples["REB"]) + np.var(proj.samples["AST"])
    pra_var = np.var(proj.samples["PRA"])
    assert pra_var > sum_var

    # Sannolikheter över + push + under = 1.0
    for line in (45.5, 49.0, 52.5):
        total = proj.prob_over("PRA", line) + proj.prob_under("PRA", line) + proj.prob_push("PRA", line)
        assert abs(total - 1.0) < 1e-9


def test_features_strictly_exclude_target_and_future_dates():
    logs = generate_demo_game_logs(seed=11, n_games_per_team=25)
    logs["game_date"] = pd.to_datetime(logs["game_date"])
    jokic = logs[logs["player_name"] == "Nikola Jokic"].sort_values("game_date").copy()
    cutoff = jokic["game_date"].iloc[15]

    summary_clean = build_player_history_summary(jokic, game_date=cutoff)
    # Injicera extrema värden på cutoff-datum och senare — får INTE påverka resultatet!
    jokic_tampered = jokic.copy()
    jokic_tampered.loc[jokic_tampered["game_date"] >= cutoff, ["pts", "reb", "ast", "min"]] = 999.0
    summary_tampered = build_player_history_summary(jokic_tampered, game_date=cutoff)

    assert summary_clean is not None and summary_tampered is not None
    assert summary_clean["games_played"] == summary_tampered["games_played"]
    assert summary_clean["pts_pm"] == summary_tampered["pts_pm"]
    assert summary_clean["min_proj_base"] == summary_tampered["min_proj_base"]

    ctx_clean = compute_team_context(logs, as_of_date=cutoff)
    logs_tampered = logs.copy()
    logs_tampered.loc[logs_tampered["game_date"] >= cutoff, "pts"] = 500.0
    ctx_tampered = compute_team_context(logs_tampered, as_of_date=cutoff)
    pd.testing.assert_frame_equal(ctx_clean, ctx_tampered)


def test_minutes_override_and_usage_bump():
    logs = generate_demo_game_logs(seed=5, n_games_per_team=25)
    logs["game_date"] = pd.to_datetime(logs["game_date"])
    target_date = logs["game_date"].max() + pd.Timedelta(days=1)

    base = project_player(logs, "Jayson Tatum", "NYK", target_date, is_home=1, n_sims=5000, seed=42)
    boosted = project_player(
        logs, "Jayson Tatum", "NYK", target_date, is_home=1, n_sims=5000, seed=42, minutes_override=40.0, usage_bump=1.10
    )
    assert base is not None and boosted is not None
    assert boosted.means["PTS"] > base.means["PTS"]
    assert boosted.means["PRA"] > base.means["PRA"]


def test_accent_insensitive_player_lookup():
    logs = generate_demo_game_logs(seed=3, n_games_per_team=15)
    logs["game_date"] = pd.to_datetime(logs["game_date"])
    logs.loc[logs["player_name"] == "Nikola Jokic", "player_name"] = "Nikola Jokić"
    target_date = logs["game_date"].max() + pd.Timedelta(days=1)

    proj = project_player(logs, "Nikola Jokic", opp_abbr="PHX", game_date=target_date, n_sims=1000, seed=1)
    assert proj is not None
    assert proj.player_name == "Nikola Jokić"
