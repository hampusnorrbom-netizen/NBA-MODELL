"""Tvåstegsprojektion (minuter -> per-minut + matchup) & korrelerad Monte Carlo-simulering."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import gamma as gamma_dist
from scipy.stats import norm

from .config import ALL_MARKETS, DEFAULT_SIMULATIONS, MARKET_COMPONENTS, normalize_player_name
from .features import (
    build_player_history_summary,
    compute_defense_vs_position,
    compute_team_context,
    estimate_league_rate_correlation,
)
from .live_context import InjuryAdjustment


@dataclass
class ProjectionResult:
    player_id: int
    player_name: str
    team_abbr: str
    opp_abbr: str
    game_date: str
    is_home: int
    is_b2b: int
    games_played: int
    min_proj: float
    min_std: float
    means: dict[str, float]
    stds: dict[str, float]
    samples: dict[str, np.ndarray]
    pos_group: str = "F"
    dvp_factors: dict[str, float] = field(default_factory=dict)
    injury_notes: list[str] = field(default_factory=list)
    applied_min_bump: float = 0.0
    applied_pts_mult: float = 1.0

    def prob_over(self, market: str, line: float) -> float:
        arr = self.samples[market]
        return float(np.mean(arr > line))

    def prob_under(self, market: str, line: float) -> float:
        arr = self.samples[market]
        return float(np.mean(arr < line))

    def prob_push(self, market: str, line: float) -> float:
        arr = self.samples[market]
        return float(np.mean(arr == line))

    def summary_row(self) -> dict:
        row = {
            "player_name": self.player_name,
            "team": self.team_abbr,
            "opp": self.opp_abbr,
            "is_home": self.is_home,
            "min_proj": round(self.min_proj, 1),
            "games": self.games_played,
        }
        for m in ALL_MARKETS:
            row[m] = round(self.means[m], 2)
            row[f"{m}_std"] = round(self.stds[m], 2)
        return row


def _ensure_psd_corr(mat: np.ndarray) -> np.ndarray:
    sym = 0.5 * (mat + mat.T)
    np.fill_diagonal(sym, 1.0)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.clip(eigvals, 1e-4, None)
    psd = eigvecs @ np.diag(eigvals) @ eigvecs.T
    d = np.sqrt(np.diag(psd))
    return psd / np.outer(d, d)


def _simulate_gamma_poisson_component(
    mu: np.ndarray,
    u: np.ndarray,
    extra_shape_k: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Drar diskreta, högerskeva utfall via Gamma-Poisson (Negative Binomial) kopplade via u."""
    k = max(2.0, float(extra_shape_k))
    # Gamma-faktor med väntevärde 1.0 och varians 1/k
    u_clipped = np.clip(u, 1e-5, 1.0 - 1e-5)
    rate_multiplier = gamma_dist.ppf(u_clipped, a=k, scale=1.0 / k)
    lam = np.clip(mu * rate_multiplier, 1e-4, None)
    return rng.poisson(lam).astype(float)


def _compute_gamma_shape(mean_mu: float, target_fano: float, min_var_contribution: float) -> float:
    """Väljer Gamma shape k så att total varians matchar spelarens empiriska Fano-faktor."""
    # Total Var(Y) = E[mu] + Var(mu) + E[mu^2]/k
    # Vi har redan bidraget från minutvariansen (min_var_contribution)
    target_var = max(mean_mu, mean_mu * target_fano)
    excess_var = target_var - mean_mu - min_var_contribution
    if excess_var <= 0.05 * mean_mu:
        return 50.0  # Nära ren Poisson (utöver minutvariansen)
    k = (mean_mu * mean_mu) / excess_var
    return float(np.clip(k, 2.5, 50.0))


def simulate_player_game(
    summary: dict,
    opp_abbr: str,
    game_date: str,
    is_home: int,
    team_context: pd.DataFrame,
    league_corr: np.ndarray,
    n_sims: int = DEFAULT_SIMULATIONS,
    seed: int | None = None,
    minutes_override: float | None = None,
    usage_bump: float = 1.0,
    pos_group: str = "F",
    dvp_context: pd.DataFrame | None = None,
    injury_adjustment: InjuryAdjustment | None = None,
) -> ProjectionResult:
    """Projicerar och simulerar korrelerade matchutfall för PTS, REB, AST och kombomarknader."""
    rng = np.random.default_rng(seed)
    team = summary["team_abbr"]
    opp = opp_abbr.strip().upper()
    pg = str(pos_group or "F").upper()

    # Hämta tempo och motståndarförsvar (default = 1.0 om laget saknas i historik)
    def _ctx(abbr: str, col: str) -> float:
        if abbr in team_context.index:
            return float(team_context.loc[abbr, col])
        return 1.0

    def _dvp(col: str, fallback: float) -> float:
        if dvp_context is not None and not dvp_context.empty and (opp, pg) in dvp_context.index:
            return float(dvp_context.loc[(opp, pg), col])
        return fallback

    team_pace = _ctx(team, "pace_factor")
    opp_pace = _ctx(opp, "pace_factor")
    pace_factor = 1.0 + 0.75 * (0.5 * (team_pace + opp_pace) - 1.0)

    overall_pts = _ctx(opp, "def_pts_factor")
    overall_reb = _ctx(opp, "def_reb_factor")
    overall_ast = _ctx(opp, "def_ast_factor")

    dvp_pts_raw = _dvp("dvp_pts_factor", overall_pts)
    dvp_reb_raw = _dvp("dvp_reb_factor", overall_reb)
    dvp_ast_raw = _dvp("dvp_ast_factor", overall_ast)

    # Blanda positionsspecifikt försvar (DvP) med lagets totala försvar
    has_dvp = dvp_context is not None and not dvp_context.empty and (opp, pg) in dvp_context.index
    w_dvp = 0.55 if has_dvp else 0.0
    def_pts = 1.0 + 0.70 * ((w_dvp * dvp_pts_raw + (1.0 - w_dvp) * overall_pts) - 1.0)
    def_reb = 1.0 + 0.65 * ((w_dvp * dvp_reb_raw + (1.0 - w_dvp) * overall_reb) - 1.0)
    def_ast = 1.0 + 0.65 * ((w_dvp * dvp_ast_raw + (1.0 - w_dvp) * overall_ast) - 1.0)

    home_pts_ast = 1.015 if is_home else 0.985
    home_reb = 1.008 if is_home else 0.992

    inj_min = injury_adjustment.minutes_bump if injury_adjustment else 0.0
    inj_pts = injury_adjustment.pts_mult if injury_adjustment else 1.0
    inj_reb = injury_adjustment.reb_mult if injury_adjustment else 1.0
    inj_ast = injury_adjustment.ast_mult if injury_adjustment else 1.0
    inj_notes = list(injury_adjustment.notes) if injury_adjustment else []

    # Steg 1: Minutprojektion
    if minutes_override is not None:
        min_proj = float(np.clip(minutes_override, 4.0, 46.0))
        min_std = min(summary["min_std"], 3.5)
    else:
        b2b_penalty = -0.8 if summary["is_b2b"] else 0.0
        min_proj = float(np.clip(summary["min_proj_base"] + b2b_penalty + inj_min, 8.0, 42.0))
        min_std = float(summary["min_std"])

    # Steg 2: Justerade per-minut-rates
    pts_pm = summary["pts_pm"] * pace_factor * def_pts * home_pts_ast * usage_bump * inj_pts
    reb_pm = summary["reb_pm"] * pace_factor * def_reb * home_reb * (1.0 + 0.4 * (usage_bump - 1.0)) * inj_reb
    ast_pm = summary["ast_pm"] * pace_factor * def_ast * home_pts_ast * (1.0 + 0.6 * (usage_bump - 1.0)) * inj_ast

    # Blanda spelarens och ligans korrelationsmatris
    if summary.get("player_corr") is not None:
        corr = _ensure_psd_corr(0.35 * summary["player_corr"] + 0.65 * league_corr)
    else:
        corr = _ensure_psd_corr(league_corr)

    # Steg 3: Simulera korrelerade matchutfall
    sim_minutes = np.clip(rng.normal(min_proj, min_std, size=n_sims), 4.0, 48.0)
    min_var = float(np.var(sim_minutes))

    chol = np.linalg.cholesky(corr)
    z = rng.standard_normal((n_sims, 3)) @ chol.T
    u = norm.cdf(z)

    mu_pts = sim_minutes * pts_pm
    mu_reb = sim_minutes * reb_pm
    mu_ast = sim_minutes * ast_pm

    k_pts = _compute_gamma_shape(float(mu_pts.mean()), summary["pts_fano"], min_var * pts_pm * pts_pm)
    k_reb = _compute_gamma_shape(float(mu_reb.mean()), summary["reb_fano"], min_var * reb_pm * reb_pm)
    k_ast = _compute_gamma_shape(float(mu_ast.mean()), summary["ast_fano"], min_var * ast_pm * ast_pm)

    pts_s = _simulate_gamma_poisson_component(mu_pts, u[:, 0], k_pts, rng)
    reb_s = _simulate_gamma_poisson_component(mu_reb, u[:, 1], k_reb, rng)
    ast_s = _simulate_gamma_poisson_component(mu_ast, u[:, 2], k_ast, rng)

    samples: dict[str, np.ndarray] = {
        "PTS": pts_s,
        "REB": reb_s,
        "AST": ast_s,
    }
    for market in ALL_MARKETS:
        if market not in samples:
            comps = MARKET_COMPONENTS[market]
            samples[market] = sum(samples[c] for c in comps)

    means = {m: float(np.mean(samples[m])) for m in ALL_MARKETS}
    stds = {m: float(np.std(samples[m])) for m in ALL_MARKETS}

    return ProjectionResult(
        player_id=summary["player_id"],
        player_name=summary["player_name"],
        team_abbr=team,
        opp_abbr=opp,
        game_date=str(pd.Timestamp(game_date).strftime("%Y-%m-%d")),
        is_home=int(is_home),
        is_b2b=int(summary["is_b2b"]),
        games_played=int(summary["games_played"]),
        min_proj=min_proj,
        min_std=min_std,
        means=means,
        stds=stds,
        samples=samples,
        pos_group=pg,
        dvp_factors={
            "PTS": round(dvp_pts_raw, 3),
            "REB": round(dvp_reb_raw, 3),
            "AST": round(dvp_ast_raw, 3),
            "PACE": round(pace_factor, 3),
        },
        injury_notes=inj_notes,
        applied_min_bump=round(inj_min, 2),
        applied_pts_mult=round(inj_pts, 3),
    )


def project_player(
    game_logs: pd.DataFrame,
    player_name: str,
    opp_abbr: str,
    game_date: str | pd.Timestamp,
    is_home: int = 1,
    n_sims: int = DEFAULT_SIMULATIONS,
    seed: int = 42,
    minutes_override: float | None = None,
    usage_bump: float = 1.0,
    team_context: pd.DataFrame | None = None,
    league_corr: np.ndarray | None = None,
    pos_map: dict[int, str] | None = None,
    dvp_context: pd.DataFrame | None = None,
    injury_adjustment: InjuryAdjustment | None = None,
) -> ProjectionResult | None:
    """Projicerar en namngiven spelare strikt baserat på matcher före game_date."""
    gdate = pd.Timestamp(game_date)
    logs = game_logs
    if not pd.api.types.is_datetime64_any_dtype(logs["game_date"]):
        logs = logs.copy()
        logs["game_date"] = pd.to_datetime(logs["game_date"])

    # Accent-okänslig exakt match först, annars substring-match om entydig
    names_norm = logs["player_name"].map(normalize_player_name)
    target = normalize_player_name(player_name)
    player_df = logs[names_norm == target]
    if player_df.empty:
        player_df = logs[names_norm.str.contains(target, regex=False, na=False)]
        if player_df["player_id"].nunique() > 1:
            matched = sorted(player_df["player_name"].unique())
            raise ValueError(f"Flertydigt spelarnamn {player_name!r}: {matched[:6]}")
    if player_df.empty:
        return None

    summary = build_player_history_summary(player_df, game_date=gdate)
    if summary is None:
        return None

    ctx = team_context if team_context is not None else compute_team_context(logs, as_of_date=gdate)
    corr = league_corr if league_corr is not None else estimate_league_rate_correlation(logs, as_of_date=gdate)
    pg = pos_map.get(summary["player_id"], "F") if pos_map else "F"
    dvp = dvp_context
    if dvp is None and pos_map:
        dvp = compute_defense_vs_position(logs, pos_map=pos_map, as_of_date=gdate)

    return simulate_player_game(
        summary=summary,
        opp_abbr=opp_abbr.strip().upper(),
        game_date=gdate.strftime("%Y-%m-%d"),
        is_home=is_home,
        team_context=ctx,
        league_corr=corr,
        n_sims=n_sims,
        seed=seed,
        minutes_override=minutes_override,
        usage_bump=usage_bump,
        pos_group=pg,
        dvp_context=dvp,
        injury_adjustment=injury_adjustment,
    )
