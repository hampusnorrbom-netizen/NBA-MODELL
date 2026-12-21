"""Strikt walk-forward backtest (ingen dataläckage) för PTS, REB, AST, PRA, PR, PA, RA."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import ALL_MARKETS, MARKET_COMPONENTS
from .features import (
    build_player_history_summary,
    compute_defense_vs_position,
    compute_team_context,
    estimate_league_rate_correlation,
)
from .model import simulate_player_game


@dataclass
class MarketBacktestMetrics:
    market: str
    n_obs: int
    mae: float
    rmse: float
    bias: float
    brier_score: float
    log_loss: float
    hit_rate_over_55: float | None
    n_over_55: int
    avg_pred_over_prob: float
    actual_over_rate: float


def _brier(probs: np.ndarray, outcomes: np.ndarray) -> float:
    return float(np.mean((probs - outcomes) ** 2))


def _log_loss(probs: np.ndarray, outcomes: np.ndarray) -> float:
    p = np.clip(probs, 1e-6, 1.0 - 1e-6)
    return float(-np.mean(outcomes * np.log(p) + (1.0 - outcomes) * np.log(1.0 - p)))


def run_walk_forward_backtest(
    game_logs: pd.DataFrame,
    min_player_games: int = 8,
    min_player_minutes: float = 15.0,
    max_eval_dates: int = 25,
    max_players_per_date: int = 60,
    n_sims: int = 2500,
    seed: int = 42,
    pos_map: dict[int, str] | None = None,
) -> tuple[pd.DataFrame, list[MarketBacktestMetrics]]:
    """Kör strikt tidsordnad out-of-sample-backtest på de senaste max_eval_dates speldagarna.

    För varje utvärderingsdatum används ENBART data strikt före det datumet.
    Som syntetisk testlina för Brier/log loss används en halvpoängslina nära spelarens
    förväntade nivå (avrundat till .5), så kalibreringen mäts utan att läcka facit.
    """
    if game_logs.empty:
        return pd.DataFrame(), []

    df = game_logs.copy()
    df["game_date"] = pd.to_datetime(df["game_date"])
    df = df.sort_values(["game_date", "game_id", "player_id"]).reset_index(drop=True)

    all_dates = sorted(df["game_date"].unique())
    if len(all_dates) <= min_player_games + 2:
        raise ValueError("För få speldagar i databasen för att köra backtest.")

    eval_dates = all_dates[max(min_player_games + 2, len(all_dates) - max_eval_dates) :]
    rng = np.random.default_rng(seed)

    # Gruppindex för snabb uppslagning av spelarhistorik
    by_player = {pid: grp for pid, grp in df.groupby("player_id", sort=False)}
    records: list[dict] = []

    for gdate in eval_dates:
        # Kontekst, DvP och korrelation strikt före gdate
        team_ctx = compute_team_context(df, as_of_date=gdate)
        league_corr = estimate_league_rate_correlation(df, as_of_date=gdate)
        dvp_ctx = compute_defense_vs_position(df, pos_map=pos_map, as_of_date=gdate) if pos_map else None

        day_games = df[df["game_date"] == gdate]
        if day_games.empty:
            continue

        # Bygg pre-game summaries FÖRST och filtrera/sortera på förväntade minuter (aldrig facit!)
        candidates: list[tuple[dict, pd.Series]] = []
        for _, row in day_games.iterrows():
            pid = int(row["player_id"])
            summary = build_player_history_summary(by_player[pid], game_date=gdate)
            if summary is None or summary["games_played"] < min_player_games:
                continue
            if summary["min_proj_base"] < min_player_minutes:
                continue
            candidates.append((summary, row))

        if not candidates:
            continue
        if len(candidates) > max_players_per_date:
            candidates.sort(key=lambda pair: pair[0]["min_proj_base"], reverse=True)
            candidates = candidates[:max_players_per_date]

        for summary, row in candidates:

            proj = simulate_player_game(
                summary=summary,
                opp_abbr=str(row["opp_abbr"]),
                game_date=gdate.strftime("%Y-%m-%d"),
                is_home=int(row["is_home"]),
                team_context=team_ctx,
                league_corr=league_corr,
                n_sims=n_sims,
                seed=int(rng.integers(0, 2**31 - 1)),
                pos_group=pos_map.get(pid, "F") if pos_map else "F",
                dvp_context=dvp_ctx,
            )
            # Använd faktisk spelad min som referens för error-analys separat; primär backtest
            # utvärderar enbart pre-game projektionen (utan facit!).
            rec = {
                "game_date": gdate.strftime("%Y-%m-%d"),
                "player_name": proj.player_name,
                "opp_abbr": proj.opp_abbr,
                "pred_min": proj.min_proj,
                "actual_min": float(row["min"]),
            }
            actuals = {
                "PTS": float(row["pts"]),
                "REB": float(row["reb"]),
                "AST": float(row["ast"]),
            }
            for market in ALL_MARKETS:
                comps = MARKET_COMPONENTS[market]
                actual_val = sum(actuals[c] for c in comps)
                pred_val = proj.means[market]
                # Testlina: halvpoängsgräns baserad på historiskt snitt (aldrig facit!)
                raw_line = (
                    sum(summary[f"{c.lower()}_pm"] for c in comps) * summary["min_proj_base"]
                )
                test_line = np.floor(raw_line) + 0.5
                p_over = proj.prob_over(market, float(test_line))
                hit_over = 1.0 if actual_val > test_line else 0.0

                rec[f"pred_{market}"] = pred_val
                rec[f"actual_{market}"] = actual_val
                rec[f"line_{market}"] = float(test_line)
                rec[f"p_over_{market}"] = p_over
                rec[f"hit_over_{market}"] = hit_over

            records.append(rec)

    detail_df = pd.DataFrame(records)
    if detail_df.empty:
        return detail_df, []

    metrics: list[MarketBacktestMetrics] = []
    for market in ALL_MARKETS:
        preds = detail_df[f"pred_{market}"].to_numpy(dtype=float)
        actuals = detail_df[f"actual_{market}"].to_numpy(dtype=float)
        probs = detail_df[f"p_over_{market}"].to_numpy(dtype=float)
        hits = detail_df[f"hit_over_{market}"].to_numpy(dtype=float)
        err = preds - actuals

        mask_55 = probs >= 0.55
        n_55 = int(np.sum(mask_55))
        hit_55 = float(np.mean(hits[mask_55])) if n_55 > 0 else None

        metrics.append(
            MarketBacktestMetrics(
                market=market,
                n_obs=len(detail_df),
                mae=float(np.mean(np.abs(err))),
                rmse=float(np.sqrt(np.mean(err ** 2))),
                bias=float(np.mean(err)),
                brier_score=_brier(probs, hits),
                log_loss=_log_loss(probs, hits),
                hit_rate_over_55=hit_55,
                n_over_55=n_55,
                avg_pred_over_prob=float(np.mean(probs)),
                actual_over_rate=float(np.mean(hits)),
            )
        )
    return detail_df, metrics
