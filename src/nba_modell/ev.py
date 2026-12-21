"""Spelvärde (+EV), devigging, fair odds, Kelly-insats och line shopping över spelbolag."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .config import (
    DEFAULT_BANKROLL,
    DEFAULT_BOOKMAKERS,
    DEFAULT_KELLY_FRACTION,
    DEFAULT_MAX_STAKE_PCT,
    DEFAULT_MIN_EV_PCT,
    DEFAULT_SIMULATIONS,
    SHARP_REFERENCE_BOOKS,
    SUPPORTED_BOOKMAKERS,
    normalize_bookmaker,
    normalize_player_name,
)
from .features import (
    build_player_history_summary,
    compute_defense_vs_position,
    compute_team_context,
    estimate_league_rate_correlation,
)
from .live_context import estimate_absence_adjustment
from .model import simulate_player_game


@dataclass
class ValueBet:
    player_name: str
    team: str
    opp: str
    market: str
    side: str
    line: float
    best_book: str
    best_odds: float
    model_mean: float
    model_std: float
    model_prob: float
    push_prob: float
    fair_odds: float
    implied_prob: float
    sharp_prob: float | None
    edge_pct: float
    ev_pct: float
    kelly_pct: float
    suggested_stake: float
    recommended_units: float
    books_compared: str
    min_proj: float
    games_played: int


def kelly_to_units(kelly_pct: float, min_units: float = 0.5, max_units: float = 3.0) -> float:
    """Omvandlar Kelly-andel (1u = 1% bankrulle) till rena 0.5u-steg mellan 0.5u och 3.0u."""
    raw_units = kelly_pct * 100.0
    rounded = round(raw_units * 2.0) / 2.0
    return float(max(min_units, min(max_units, rounded)))


def ev_to_units(ev_pct: float, min_units: float = 0.5, max_units: float = 3.0) -> float:
    """Linjär insatsskala efter värde %: <5% -> 0.5u, 5% -> 1.0u, 20%+ -> 3.0u (0.5u-steg)."""
    ev_points = ev_pct * 100.0
    if ev_points < 5.0:
        return float(min_units)
    if ev_points >= 20.0:
        return float(max_units)
    # 2.0u spann över 15 procentenheter (5% -> 20%) = +0.5u per 3.75% EV
    steps = int((ev_points - 5.0) // 3.75)
    return float(min(max_units, 1.0 + steps * 0.5))


def implied_probability(decimal_odds: float) -> float:
    if decimal_odds <= 1.0:
        raise ValueError(f"Ogiltigt decimalodds: {decimal_odds}")
    return 1.0 / decimal_odds


def devig_multiplicative(over_odds: float, under_odds: float) -> tuple[float, float, float]:
    """Tar bort bolagets marginal (multiplikativ metod). Returnerar (p_over, p_under, vig_pct)."""
    p_over_raw = implied_probability(over_odds)
    p_under_raw = implied_probability(under_odds)
    total = p_over_raw + p_under_raw
    vig = total - 1.0
    return p_over_raw / total, p_under_raw / total, vig


def expected_value(win_prob: float, decimal_odds: float, push_prob: float = 0.0) -> float:
    """EV som andel av insatsen (hanterar även hela linor med push)."""
    loss_prob = max(0.0, 1.0 - win_prob - push_prob)
    return win_prob * (decimal_odds - 1.0) - loss_prob


def fair_odds_from_probs(win_prob: float, push_prob: float = 0.0) -> float:
    """Fair decimalodds givet vinst- och push-sannolikhet."""
    effective = win_prob / max(1e-9, 1.0 - push_prob)
    if effective <= 1e-6:
        return 999.0
    return 1.0 / effective


def fractional_kelly(
    win_prob: float,
    decimal_odds: float,
    push_prob: float = 0.0,
    kelly_multiplier: float = DEFAULT_KELLY_FRACTION,
    max_stake_pct: float = DEFAULT_MAX_STAKE_PCT,
) -> float:
    """Returnerar föreslagen insats som andel av bankrullen (t.ex. 0.015 = 1.5%)."""
    b = decimal_odds - 1.0
    if b <= 0.0:
        return 0.0
    non_push = max(1e-9, 1.0 - push_prob)
    p = win_prob / non_push
    q = 1.0 - p
    full_kelly = (b * p - q) / b
    if full_kelly <= 0.0:
        return 0.0
    return float(min(max_stake_pct, full_kelly * kelly_multiplier))


def _format_book_label(book_key: str) -> str:
    return SUPPORTED_BOOKMAKERS.get(book_key, book_key.title())


def scan_for_value(
    game_logs: pd.DataFrame,
    odds_df: pd.DataFrame,
    game_date: str | pd.Timestamp,
    bankroll: float = DEFAULT_BANKROLL,
    kelly_fraction: float = DEFAULT_KELLY_FRACTION,
    max_stake_pct: float = DEFAULT_MAX_STAKE_PCT,
    min_ev_pct: float = DEFAULT_MIN_EV_PCT,
    allowed_books: tuple[str, ...] = DEFAULT_BOOKMAKERS,
    sharp_books: tuple[str, ...] = SHARP_REFERENCE_BOOKS,
    n_sims: int = DEFAULT_SIMULATIONS,
    seed: int = 42,
    pos_map: dict[int, str] | None = None,
    out_by_team: dict[str, list[str]] | None = None,
) -> tuple[list[ValueBet], list[str]]:
    """Skannar odds mot modellens simuleringar och väljer bästa lina/odds bland valda spelbolag."""
    if odds_df.empty:
        return [], ["Inga oddsrader att skanna."]

    gdate = pd.Timestamp(game_date)
    logs = game_logs if pd.api.types.is_datetime64_any_dtype(game_logs["game_date"]) else game_logs.assign(game_date=pd.to_datetime(game_logs["game_date"]))
    team_ctx = compute_team_context(logs, as_of_date=gdate)
    league_corr = estimate_league_rate_correlation(logs, as_of_date=gdate)
    dvp_ctx = compute_defense_vs_position(logs, pos_map=pos_map, as_of_date=gdate) if pos_map else None

    # Förberäkna normaliserat spelarnamn och grupperade spelarloggar EN gång (10x snabbare i molnet!)
    unique_names = logs["player_name"].dropna().unique()
    name_lookup = {nm: normalize_player_name(nm) for nm in unique_names}
    norm_series = logs["player_name"].map(name_lookup)
    by_player_norm: dict[str, pd.DataFrame] = {k: g for k, g in logs.groupby(norm_series, sort=False)}
    latest_team_norm: dict[str, str] = {
        k: str(g.sort_values("game_date")["team_abbr"].iloc[-1]) for k, g in by_player_norm.items() if not g.empty
    }

    df = odds_df.copy()
    df["bookmaker"] = df["bookmaker"].apply(normalize_bookmaker)
    allowed_set = {normalize_bookmaker(b) for b in allowed_books}
    sharp_set = {normalize_bookmaker(b) for b in sharp_books}

    warnings: list[str] = []
    projection_cache: dict[tuple[str, str, int, float | None, float], object] = {}
    results: list[ValueBet] = []

    group_cols = ["player_name", "market", "line"]
    for (player_name, market, line), grp in df.groupby(group_cols, sort=False):
        first = grp.iloc[0]
        opp_abbr = str(first.get("opp_abbr", "") or "").strip().upper()
        is_home = int(first.get("is_home", 1))
        min_ov = first.get("minutes_override")
        min_override = float(min_ov) if pd.notna(min_ov) and str(min_ov).strip() != "" else None
        usage_raw = first.get("usage_bump")
        usage_bump = float(usage_raw) if pd.notna(usage_raw) and str(usage_raw).strip() != "" else 1.0

        p_key = normalize_player_name(str(player_name))
        cache_key = (p_key, opp_abbr, is_home, min_override, usage_bump)
        if cache_key not in projection_cache:
            player_df = by_player_norm.get(p_key)
            if player_df is None:
                # Fallback substring-match bara om exakt namn saknas
                matches = [k for k in by_player_norm if p_key in k]
                if len(matches) == 1:
                    player_df = by_player_norm[matches[0]]
                    p_key = matches[0]
                elif len(matches) > 1:
                    warnings.append(f"Flertydigt spelarnamn {player_name!r}")
                    player_df = None

            proj = None
            if player_df is not None:
                summary = build_player_history_summary(player_df, game_date=gdate)
                if summary is not None:
                    inj_adj = None
                    if out_by_team:
                        p_team = latest_team_norm.get(p_key, "")
                        absent = out_by_team.get(p_team, [])
                        if absent:
                            team_only = logs[logs["team_abbr"] == p_team]
                            inj_adj = estimate_absence_adjustment(
                                game_logs=team_only,
                                player_name=summary["player_name"],
                                team_abbr=p_team,
                                absent_teammates=absent,
                                as_of_date=gdate,
                            )
                    pg = pos_map.get(summary["player_id"], "F") if pos_map else "F"
                    proj = simulate_player_game(
                        summary=summary,
                        opp_abbr=opp_abbr,
                        game_date=gdate.strftime("%Y-%m-%d"),
                        is_home=is_home,
                        team_context=team_ctx,
                        league_corr=league_corr,
                        n_sims=n_sims,
                        seed=seed,
                        minutes_override=min_override,
                        usage_bump=usage_bump,
                        pos_group=pg,
                        dvp_context=dvp_ctx,
                        injury_adjustment=inj_adj,
                    )
            projection_cache[cache_key] = proj

        proj = projection_cache[cache_key]
        if proj is None:
            warnings.append(f"Hoppade över {player_name} ({market} {line}): saknar tillräcklig historik.")
            continue

        # Beräkna skarp referenssannolikhet om t.ex. Pinnacle finns i datan
        sharp_grp = grp[grp["bookmaker"].isin(sharp_set)]
        sharp_probs: dict[str, float] = {}
        if not sharp_grp.empty:
            srow = sharp_grp.iloc[0]
            if pd.notna(srow.get("over_odds")) and pd.notna(srow.get("under_odds")):
                po, pu, _ = devig_multiplicative(float(srow["over_odds"]), float(srow["under_odds"]))
                sharp_probs = {"over": po, "under": pu}

        # Line shopping bara över användarens valda spelbolag
        playable = grp[grp["bookmaker"].isin(allowed_set)]
        if playable.empty:
            continue

        p_over = proj.prob_over(market, float(line))
        p_under = proj.prob_under(market, float(line))
        p_push = proj.prob_push(market, float(line))

        for side, col, win_p in (("over", "over_odds", p_over), ("under", "under_odds", p_under)):
            valid = playable[playable[col].notna() & (pd.to_numeric(playable[col], errors="coerce") > 1.0)].copy()
            if valid.empty:
                continue
            valid[col] = valid[col].astype(float)
            valid = valid.sort_values(col, ascending=False)
            best_row = valid.iloc[0]
            best_odds = float(best_row[col])
            best_book = _format_book_label(str(best_row["bookmaker"]))

            ev = expected_value(win_p, best_odds, push_prob=p_push)
            imp = implied_probability(best_odds)
            fair = fair_odds_from_probs(win_p, push_prob=p_push)
            eff_p = win_p / max(1e-9, 1.0 - p_push)
            edge = eff_p - imp
            k_pct = fractional_kelly(
                win_p,
                best_odds,
                push_prob=p_push,
                kelly_multiplier=kelly_fraction,
                max_stake_pct=max_stake_pct,
            )

            if ev < min_ev_pct:
                continue

            compared = ", ".join(
                f"{_format_book_label(str(r['bookmaker']))}:{float(r[col]):.2f}"
                for _, r in valid.iterrows()
            )
            rec_units = ev_to_units(ev, min_units=0.5, max_units=3.0)
            unit_value = bankroll * 0.01  # 1u = 1% av bankrullen
            results.append(
                ValueBet(
                    player_name=proj.player_name,
                    team=proj.team_abbr,
                    opp=proj.opp_abbr,
                    market=market,
                    side=side.upper(),
                    line=float(line),
                    best_book=best_book,
                    best_odds=best_odds,
                    model_mean=round(proj.means[market], 2),
                    model_std=round(proj.stds[market], 2),
                    model_prob=win_p,
                    push_prob=p_push,
                    fair_odds=round(fair, 2),
                    implied_prob=imp,
                    sharp_prob=sharp_probs.get(side),
                    edge_pct=edge,
                    ev_pct=ev,
                    kelly_pct=k_pct,
                    suggested_stake=round(unit_value * rec_units, 0),
                    recommended_units=rec_units,
                    books_compared=compared,
                    min_proj=round(proj.min_proj, 1),
                    games_played=proj.games_played,
                )
            )

    results.sort(key=lambda x: x.ev_pct, reverse=True)
    return results, warnings
