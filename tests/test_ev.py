"""Tester för devigging, EV%, Kelly-insats och line shopping över 4 spelbolag."""

from __future__ import annotations

import pandas as pd

from nba_modell.config import normalize_bookmaker
from nba_modell.data_fetcher import generate_demo_game_logs
from nba_modell.ev import devig_multiplicative, expected_value, fractional_kelly, scan_for_value


def test_bookmaker_alias_bettson():
    assert normalize_bookmaker("bettson") == "betsson"
    assert normalize_bookmaker("BetMGM.se") == "betmgm"
    assert normalize_bookmaker("Unibet_EU") == "unibet"
    assert normalize_bookmaker("Bet 365") == "bet365"


def test_devig_and_ev_math():
    po, pu, vig = devig_multiplicative(1.91, 1.91)
    assert abs(po - 0.5) < 1e-6
    assert abs(pu - 0.5) < 1e-6
    assert vig > 0.04

    assert abs(expected_value(0.50, 2.00) - 0.0) < 1e-9
    assert abs(expected_value(0.55, 2.00) - 0.10) < 1e-9
    # Samma vinstsannolikhet men 10% push minskar förlustsannolikheten -> högre EV
    assert abs(expected_value(0.55, 2.00, push_prob=0.10) - 0.20) < 1e-9
    # När ett +EV-spel skalar ner med push-sannolikhet sjunker EV proportionellt
    assert expected_value(0.55 * 0.9, 2.00, push_prob=0.10) < expected_value(0.55, 2.00, push_prob=0.0)

    assert fractional_kelly(0.45, 2.00) == 0.0
    stake = fractional_kelly(0.55, 2.00, kelly_multiplier=0.25, max_stake_pct=0.03)
    assert 0.02 < stake <= 0.03


def test_line_shopping_picks_best_bookmaker():
    logs = generate_demo_game_logs(seed=42, n_games_per_team=30)
    logs["game_date"] = pd.to_datetime(logs["game_date"])
    gdate = logs["game_date"].max() + pd.Timedelta(days=1)

    odds_df = pd.DataFrame(
        [
            {"game_date": gdate.strftime("%Y-%m-%d"), "player_name": "Nikola Jokic", "opp_abbr": "PHX", "is_home": 1, "market": "PRA", "line": 30.5, "bookmaker": "Bet365", "over_odds": 1.40, "under_odds": 2.60},
            {"game_date": gdate.strftime("%Y-%m-%d"), "player_name": "Nikola Jokic", "opp_abbr": "PHX", "is_home": 1, "market": "PRA", "line": 30.5, "bookmaker": "Bettson", "over_odds": 1.65, "under_odds": 2.20},
            {"game_date": gdate.strftime("%Y-%m-%d"), "player_name": "Nikola Jokic", "opp_abbr": "PHX", "is_home": 1, "market": "PRA", "line": 30.5, "bookmaker": "Unibet", "over_odds": 1.50, "under_odds": 2.40},
            {"game_date": gdate.strftime("%Y-%m-%d"), "player_name": "Nikola Jokic", "opp_abbr": "PHX", "is_home": 1, "market": "PRA", "line": 30.5, "bookmaker": "BetMGM", "over_odds": 1.45, "under_odds": 2.50},
            # Pinnacle som skarp referens (ska inte dyka upp som bästa spelbolag)
            {"game_date": gdate.strftime("%Y-%m-%d"), "player_name": "Nikola Jokic", "opp_abbr": "PHX", "is_home": 1, "market": "PRA", "line": 30.5, "bookmaker": "Pinnacle", "over_odds": 1.99, "under_odds": 1.99},
        ]
    )
    bets, _ = scan_for_value(logs, odds_df, game_date=gdate, min_ev_pct=0.05, n_sims=3000)
    over_bets = [b for b in bets if b.side == "OVER"]
    assert len(over_bets) == 1
    assert over_bets[0].best_book == "Betsson"
    assert over_bets[0].best_odds == 1.65
    assert over_bets[0].sharp_prob is not None
