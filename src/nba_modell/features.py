"""Läckagefri feature-pipeline för spelare, tempo och motståndarförsvar."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_team_context(game_logs: pd.DataFrame, as_of_date: pd.Timestamp | None = None) -> pd.DataFrame:
    """Beräknar lagets tempo (pace) och tillåtna PTS/REB/AST per match före as_of_date.

    Returns DataFrame indexerad per team_abbr med relativa faktorer mot ligasnittet (1.0 = snitt).
    """
    df = game_logs.copy()
    df["game_date"] = pd.to_datetime(df["game_date"])
    if as_of_date is not None:
        df = df[df["game_date"] < pd.Timestamp(as_of_date)]
    if df.empty:
        return pd.DataFrame(
            columns=["pace_factor", "def_pts_factor", "def_reb_factor", "def_ast_factor", "team_games"]
        )

    # Summera spelarloggar till lag-matchnivå
    team_game = (
        df.groupby(["game_id", "game_date", "team_abbr", "opp_abbr"], as_index=False)
        .agg(
            team_pts=("pts", "sum"),
            team_reb=("reb", "sum"),
            team_ast=("ast", "sum"),
            team_fga=("fga", "sum"),
            team_fta=("fta", "sum"),
            team_oreb=("oreb", "sum"),
            team_tov=("tov", "sum"),
        )
    )
    team_game["poss"] = (
        team_game["team_fga"] + 0.44 * team_game["team_fta"] - team_game["team_oreb"] + team_game["team_tov"]
    ).clip(lower=60.0)

    # Självjoin för att få motståndarens siffror (vad laget släpper till)
    opp_cols = team_game[["game_id", "team_abbr", "team_pts", "team_reb", "team_ast", "poss"]].rename(
        columns={
            "team_abbr": "opp_abbr",
            "team_pts": "opp_pts",
            "team_reb": "opp_reb",
            "team_ast": "opp_ast",
            "poss": "opp_poss",
        }
    )
    merged = team_game.merge(opp_cols, on=["game_id", "opp_abbr"], how="inner")
    merged["game_pace"] = 0.5 * (merged["poss"] + merged["opp_poss"])

    if merged.empty:
        return pd.DataFrame(
            columns=["pace_factor", "def_pts_factor", "def_reb_factor", "def_ast_factor", "team_games"]
        )

    # Räkna ligasnitt per 100 possessions (och pace per match)
    league_pace = merged["game_pace"].mean()
    league_pts_100 = (merged["opp_pts"] / merged["game_pace"]).mean()
    league_reb_100 = (merged["opp_reb"] / merged["game_pace"]).mean()
    league_ast_100 = (merged["opp_ast"] / merged["game_pace"]).mean()

    # Använd senaste 25 matcher per lag med shrinkage mot 1.0 för stabilitet
    merged = merged.sort_values("game_date")
    rows = []
    prior_games = 8.0
    for team, grp in merged.groupby("team_abbr"):
        recent = grp.tail(25)
        n = float(len(recent))
        w = n / (n + prior_games)
        pace_raw = recent["game_pace"].mean() / league_pace if league_pace > 0 else 1.0
        pts_raw = (recent["opp_pts"] / recent["game_pace"]).mean() / league_pts_100 if league_pts_100 > 0 else 1.0
        reb_raw = (recent["opp_reb"] / recent["game_pace"]).mean() / league_reb_100 if league_reb_100 > 0 else 1.0
        ast_raw = (recent["opp_ast"] / recent["game_pace"]).mean() / league_ast_100 if league_ast_100 > 0 else 1.0

        rows.append(
            {
                "team_abbr": team,
                "team_games": int(n),
                "pace_factor": float(np.clip(1.0 + w * (pace_raw - 1.0), 0.90, 1.12)),
                "def_pts_factor": float(np.clip(1.0 + w * (pts_raw - 1.0), 0.85, 1.18)),
                "def_reb_factor": float(np.clip(1.0 + w * (reb_raw - 1.0), 0.85, 1.18)),
                "def_ast_factor": float(np.clip(1.0 + w * (ast_raw - 1.0), 0.82, 1.22)),
            }
        )
    return pd.DataFrame(rows).set_index("team_abbr")


def compute_defense_vs_position(
    game_logs: pd.DataFrame,
    pos_map: dict[int, str],
    as_of_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Beräknar positionsspecifikt försvar (DvP) — vad varje lag släpper till per minut mot G, F, C.

    Returns DataFrame indexerad av (opp_abbr, pos_group) med relativa faktorer mot ligasnittet (1.0 = snitt).
    Strikt läckagefri: använder bara matcher före as_of_date.
    """
    cols = ["dvp_pts_factor", "dvp_reb_factor", "dvp_ast_factor", "dvp_minutes"]
    if game_logs.empty or not pos_map:
        return pd.DataFrame(columns=cols)

    df = game_logs.copy()
    df["game_date"] = pd.to_datetime(df["game_date"])
    if as_of_date is not None:
        df = df[df["game_date"] < pd.Timestamp(as_of_date)]
    df = df[df["min"] >= 8.0].copy()
    if df.empty:
        return pd.DataFrame(columns=cols)

    df["pos_group"] = df["player_id"].map(pos_map).fillna("F")

    # Ligasnitt per minut per positionsgrupp
    league = (
        df.groupby("pos_group", as_index=False)
        .agg(l_pts=("pts", "sum"), l_reb=("reb", "sum"), l_ast=("ast", "sum"), l_min=("min", "sum"))
    )
    league_rates = {
        str(r["pos_group"]): (
            float(r["l_pts"] / max(1.0, r["l_min"])),
            float(r["l_reb"] / max(1.0, r["l_min"])),
            float(r["l_ast"] / max(1.0, r["l_min"])),
        )
        for _, r in league.iterrows()
    }

    # Begränsa till senaste 60 lag-speldagar för att fånga nuvarande försvarsnivå
    cutoff_recent = df["game_date"].max() - pd.Timedelta(days=120)
    recent = df[df["game_date"] >= cutoff_recent]
    grouped = (
        recent.groupby(["opp_abbr", "pos_group"], as_index=False)
        .agg(pts=("pts", "sum"), reb=("reb", "sum"), ast=("ast", "sum"), mins=("min", "sum"))
    )

    prior_minutes = 600.0  # Stabil krympning vid tidig säsong
    rows: list[dict] = []
    for _, r in grouped.iterrows():
        opp = str(r["opp_abbr"])
        pg = str(r["pos_group"])
        lp, lr, la = league_rates.get(pg, (0.45, 0.16, 0.10))
        mins = float(r["mins"])
        w = mins / (mins + prior_minutes)
        pts_raw = (float(r["pts"]) / max(1.0, mins)) / max(1e-6, lp)
        reb_raw = (float(r["reb"]) / max(1.0, mins)) / max(1e-6, lr)
        ast_raw = (float(r["ast"]) / max(1.0, mins)) / max(1e-6, la)

        rows.append(
            {
                "opp_abbr": opp,
                "pos_group": pg,
                "dvp_pts_factor": float(np.clip(1.0 + w * (pts_raw - 1.0), 0.84, 1.18)),
                "dvp_reb_factor": float(np.clip(1.0 + w * (reb_raw - 1.0), 0.84, 1.18)),
                "dvp_ast_factor": float(np.clip(1.0 + w * (ast_raw - 1.0), 0.82, 1.22)),
                "dvp_minutes": float(round(mins, 1)),
            }
        )
    return pd.DataFrame(rows).set_index(["opp_abbr", "pos_group"])


def estimate_league_rate_correlation(game_logs: pd.DataFrame, as_of_date: pd.Timestamp | None = None) -> np.ndarray:
    """Uppskattar 3x3-korrelationsmatris för per-minut-residualer av (PTS, REB, AST)."""
    df = game_logs.copy()
    df["game_date"] = pd.to_datetime(df["game_date"])
    if as_of_date is not None:
        df = df[df["game_date"] < pd.Timestamp(as_of_date)]
    df = df[df["min"] >= 12.0]
    default_corr = np.array(
        [
            [1.00, 0.12, 0.15],
            [0.12, 1.00, 0.10],
            [0.15, 0.10, 1.00],
        ],
        dtype=float,
    )
    if len(df) < 120:
        return default_corr

    # Per-minut-avvikelse från varje spelares eget snitt
    rates = pd.DataFrame(
        {
            "player_id": df["player_id"],
            "pts_pm": df["pts"] / df["min"],
            "reb_pm": df["reb"] / df["min"],
            "ast_pm": df["ast"] / df["min"],
        }
    )
    means = rates.groupby("player_id")[["pts_pm", "reb_pm", "ast_pm"]].transform("mean")
    res = rates[["pts_pm", "reb_pm", "ast_pm"]] - means
    corr = res.corr().to_numpy(dtype=float)
    if not np.all(np.isfinite(corr)):
        return default_corr
    # Krymp något mot default för numerisk stabilitet & säkerställ PSD
    corr = 0.75 * corr + 0.25 * default_corr
    np.fill_diagonal(corr, 1.0)
    eigvals, eigvecs = np.linalg.eigh(corr)
    eigvals = np.clip(eigvals, 1e-4, None)
    psd = eigvecs @ np.diag(eigvals) @ eigvecs.T
    d = np.sqrt(np.diag(psd))
    return psd / np.outer(d, d)


def _ewma_last(values: np.ndarray, halflife: float) -> float:
    if len(values) == 0:
        return 0.0
    if len(values) == 1:
        return float(values[0])
    ages = np.arange(len(values) - 1, -1, -1, dtype=float)
    weights = np.exp(-np.log(2.0) * ages / halflife)
    return float(np.dot(values, weights) / weights.sum())


def build_player_history_summary(
    player_history: pd.DataFrame,
    game_date: pd.Timestamp,
    starter_ids: set[int] | None = None,
    bench_ids: set[int] | None = None,
) -> dict | None:
    """Sammanfattar en spelares historik strikt före game_date (prioriterar nuvarande säsong/lag)."""
    hist_all = player_history[player_history["game_date"] < pd.Timestamp(game_date)].sort_values("game_date")
    hist_all = hist_all[hist_all["min"] >= 6.0]
    if len(hist_all) < 3:
        return None

    # Prioritera nuvarande lag & aktuell säsong så gamla roller/trades inte förstör projektionen
    latest_team = str(hist_all["team_abbr"].iloc[-1])
    latest_season = str(hist_all["season"].iloc[-1]) if "season" in hist_all.columns else ""
    hist_curr_team = hist_all[hist_all["team_abbr"] == latest_team]
    hist_curr_season_team = (
        hist_curr_team[hist_curr_team["season"] == latest_season] if latest_season else hist_curr_team
    )

    if len(hist_curr_season_team) >= 8:
        hist = hist_curr_season_team
    elif len(hist_curr_team) >= 6:
        hist = hist_curr_team
    else:
        hist = hist_all

    # Använd bredare säsongs-/karriärbas enbart för långsiktig stabilitet & korrelation
    mins = hist["min"].to_numpy(dtype=float)
    pts = hist["pts"].to_numpy(dtype=float)
    reb = hist["reb"].to_numpy(dtype=float)
    ast = hist["ast"].to_numpy(dtype=float)
    fga = hist["fga"].to_numpy(dtype=float) if "fga" in hist.columns else pts * 0.72
    fta = hist["fta"].to_numpy(dtype=float) if "fta" in hist.columns else pts * 0.24
    tov = hist["tov"].to_numpy(dtype=float) if "tov" in hist.columns else np.zeros_like(pts)

    n = len(hist)
    recent_mins = mins[-12:]
    min_ewma = _ewma_last(mins, halflife=5.0)
    min_l5 = float(mins[-5:].mean())
    min_base = float(mins[-25:].mean())
    # Reagera snabbare på verkliga roll-/minutändringar i nuvarande lag
    proj_min_base = 0.50 * min_ewma + 0.25 * min_l5 + 0.25 * min_base
    min_std = float(np.std(recent_mins, ddof=1)) if len(recent_mins) >= 3 else 4.5
    min_std = float(np.clip(min_std, 2.2, 8.5))

    # Usage-proxy (skott + 0.44*straffkast + turnovers per minut) & effektivitetsregression
    usage_events = fga + 0.44 * fta + tov
    shot_attempts = fga + 0.44 * fta
    usg_pm_recent = _ewma_last(usage_events / mins, halflife=5.0)
    usg_pm_base = float(usage_events.sum() / max(1.0, mins.sum()))
    usg_pm = 0.55 * usg_pm_recent + 0.45 * usg_pm_base
    # Lag-relativ / formmässig USG-trend (L5 vs bas, krympt och klampad så den fångar verklig rollförskjutning)
    usg_pm_l5 = float(usage_events[-5:].sum() / max(1.0, mins[-5:].sum()))
    usg_ratio_raw = usg_pm_l5 / max(0.05, usg_pm_base)
    w_usg = float(min(0.40, n / (n + 14.0) * 0.45))
    usg_trend_factor = float(np.clip(1.0 + w_usg * (usg_ratio_raw - 1.0), 0.94, 1.07))

    # Regressa het/kall skytteform mot spelarens normala TS-effektivitet (poäng per avslut)
    pts_per_tsa_base = float(pts.sum() / max(1.0, shot_attempts.sum()))
    pts_per_tsa_l5 = float(pts[-5:].sum() / max(1.0, shot_attempts[-5:].sum()))
    # Om spelaren skjutit extremt hett/kallt senaste 5 matcherna, jämna ut tillbaka
    eff_ratio = float(np.clip(pts_per_tsa_l5 / max(0.4, pts_per_tsa_base), 0.70, 1.35))
    shooting_luck_factor = float(1.0 + 0.15 * (1.0 / eff_ratio - 1.0)) if abs(eff_ratio - 1.0) > 0.10 else 1.0

    # Per-minut-produktion med viktad recency + krympning mot stabil bas
    def _rate_est(stat: np.ndarray, stat_all: np.ndarray, mins_all: np.ndarray, halflife: float = 7.0) -> tuple[float, float]:
        per_min = stat / mins
        curr_rate = float(stat.sum() / mins.sum())
        prior_rate = float(stat_all.sum() / mins_all.sum())
        # Blanda in lite av totala basen bara om nuvarande lag/säsong har få matcher
        w_curr = float(n / (n + 6.0))
        stable_rate = w_curr * curr_rate + (1.0 - w_curr) * prior_rate
        recent_rate = _ewma_last(per_min, halflife=halflife)
        rec_weight = min(0.55, n / (n + 10.0) * 0.60)
        est = rec_weight * recent_rate + (1.0 - rec_weight) * stable_rate
        # Överdispersion (Fano-faktor: varians / medelvärde)
        stat_recent = stat[-20:]
        mean_r = float(stat_recent.mean())
        var_r = float(np.var(stat_recent, ddof=1)) if len(stat_recent) >= 4 else mean_r * 1.25
        fano = float(np.clip(var_r / max(mean_r, 0.5), 0.95, 2.7))
        return max(0.01, est), fano

    mins_all = hist_all["min"].to_numpy(dtype=float)
    pts_pm, pts_fano = _rate_est(pts, hist_all["pts"].to_numpy(dtype=float), mins_all)
    reb_pm, reb_fano = _rate_est(reb, hist_all["reb"].to_numpy(dtype=float), mins_all)
    ast_pm, ast_fano = _rate_est(ast, hist_all["ast"].to_numpy(dtype=float), mins_all)

    # Justera pts_pm mycket försiktigt för extrem skyttevarians senaste 5
    pts_pm *= shooting_luck_factor

    # Spelarspecifik korrelation blandas med liga-korrelation i model.py
    player_corr = None
    if len(hist_all) >= 12:
        rates_df = pd.DataFrame(
            {
                "p": hist_all["pts"].to_numpy(dtype=float) / mins_all,
                "r": hist_all["reb"].to_numpy(dtype=float) / mins_all,
                "a": hist_all["ast"].to_numpy(dtype=float) / mins_all,
            }
        )
        c = rates_df.corr().to_numpy(dtype=float)
        if np.all(np.isfinite(c)):
            player_corr = c

    # Schema / trötthet: back-to-back, 3-in-4 nights, utvilad
    gdate_ts = pd.Timestamp(game_date)
    last_date = hist_all["game_date"].iloc[-1]
    rest_days = int((gdate_ts - last_date).days)
    is_b2b = 1 if rest_days <= 1 else 0
    games_last_4d = int((hist_all["game_date"] >= (gdate_ts - pd.Timedelta(days=4))).sum())
    is_3_in_4 = 1 if games_last_4d >= 2 else 0

    pid = int(hist["player_id"].iloc[-1])
    if bench_ids is not None and pid in bench_ids:
        is_starter = 0  # bekräftat/väntat på bänken enligt lineup
    else:
        is_starter = 1 if (starter_ids is not None and pid in starter_ids) else (1 if proj_min_base >= 26.0 else 0)

    return {
        "player_id": pid,
        "player_name": str(hist["player_name"].iloc[-1]),
        "team_abbr": latest_team,
        "games_played": n,
        "games_curr_season_team": len(hist_curr_season_team),
        "games_total": len(hist_all),
        "min_proj_base": proj_min_base,
        "min_std": min_std,
        "pts_pm": pts_pm,
        "reb_pm": reb_pm,
        "ast_pm": ast_pm,
        "usg_pm": float(usg_pm),
        "usg_trend_factor": float(round(usg_trend_factor, 3)),
        "pts_per_tsa": float(pts_per_tsa_base),
        "shooting_luck_factor": float(round(shooting_luck_factor, 3)),
        "pts_fano": pts_fano,
        "reb_fano": reb_fano,
        "ast_fano": ast_fano,
        "pts_l5": float(pts[-5:].mean()),
        "reb_l5": float(reb[-5:].mean()),
        "ast_l5": float(ast[-5:].mean()),
        "rest_days": rest_days,
        "is_b2b": is_b2b,
        "is_3_in_4": is_3_in_4,
        "is_starter": is_starter,
        "player_corr": player_corr,
    }


def detect_projected_starters(game_logs: pd.DataFrame, as_of_date: pd.Timestamp | None = None) -> set[int]:
    """Identifierar varje lags sannolika startspelare (topp 5 i minuter senaste 6 lagmatcherna)."""
    if game_logs.empty:
        return set()
    df = game_logs if pd.api.types.is_datetime64_any_dtype(game_logs["game_date"]) else game_logs.copy()
    if not pd.api.types.is_datetime64_any_dtype(df["game_date"]):
        df["game_date"] = pd.to_datetime(df["game_date"])
    if as_of_date is not None:
        df = df[df["game_date"] < pd.Timestamp(as_of_date)]
    if df.empty:
        return set()

    cutoff = df["game_date"].max() - pd.Timedelta(days=35)
    recent = df[df["game_date"] >= cutoff]
    if recent.empty:
        return set()

    # Använd spelarens senaste lag
    latest_team = recent.sort_values("game_date").groupby("player_id")["team_abbr"].last()
    avg_min = recent.groupby("player_id").agg(avg_min=("min", "mean"), games=("game_id", "nunique"))
    joined = avg_min.join(latest_team)
    joined = joined[joined["games"] >= 2]

    starters: set[int] = set()
    for _, grp in joined.groupby("team_abbr"):
        top5 = grp.sort_values("avg_min", ascending=False).head(5)
        starters.update(int(pid) for pid in top5.index)
    return starters


def compute_player_h2h_factors(
    player_history: pd.DataFrame,
    opp_abbr: str,
    game_date: pd.Timestamp,
    min_games: int = 3,
) -> dict:
    """Beräknar försiktigt krympta H2H-faktorer för en spelare mot opp_abbr (strikt före game_date).

    Returnerar dict med pts/reb/ast-multiplikatorer (1.0 = neutralt) samt n_games.
    """
    neutral = {"n_games": 0, "pts": 1.0, "reb": 1.0, "ast": 1.0}
    if player_history.empty or not opp_abbr:
        return neutral
    hist = player_history[
        (player_history["game_date"] < pd.Timestamp(game_date)) & (player_history["min"] >= 8.0)
    ]
    if len(hist) < 8:
        return neutral
    h2h = hist[hist["opp_abbr"] == opp_abbr.strip().upper()]
    n = len(h2h)
    if n < min_games:
        return {"n_games": int(n), "pts": 1.0, "reb": 1.0, "ast": 1.0}

    # Krymp hårt mot 1.0 så få matcher aldrig styr över hela projektionen
    w = float(n / (n + 14.0))
    total_min = float(hist["min"].sum())
    h2h_min = float(h2h["min"].sum())
    out: dict = {"n_games": int(n)}
    for stat in ("pts", "reb", "ast"):
        base_pm = float(hist[stat].sum() / max(1.0, total_min))
        h2h_pm = float(h2h[stat].sum() / max(1.0, h2h_min))
        if base_pm <= 0.02:
            out[stat] = 1.0
        else:
            raw_ratio = h2h_pm / base_pm
            out[stat] = float(np.clip(1.0 + w * (raw_ratio - 1.0), 0.92, 1.09))
    return out
