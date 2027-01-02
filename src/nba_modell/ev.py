"""Spelvärde (+EV), devigging, fair odds, Kelly-insats och line shopping över spelbolag."""

from __future__ import annotations

import re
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
    MARKET_COMPONENTS,
    MARKET_LABELS_SV,
    normalize_bookmaker,
    normalize_player_name,
)
from .features import (
    build_player_history_summary,
    compute_defense_vs_position,
    compute_player_h2h_factors,
    compute_team_context,
    detect_projected_starters,
    estimate_league_rate_correlation,
)
from .live_context import estimate_absence_adjustment, estimate_opponent_def_adjustment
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
    raw_model_prob: float = 0.0
    raw_ev_pct: float = 0.0
    is_starter: int = 0
    quality_grade: str = "B"
    reasons: str = ""
    explanation: str = ""
    lineup_status: str = ""
    lineup_warning: bool = False
    model_weight: float = 0.55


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


def _explain_note(note: str) -> str | None:
    """Översätter en kort modelltagg till en förståelig svensk mening (None = hoppa över)."""
    n = note.strip()
    m = re.search(r"([+-]?\d+(?:\.\d+)?)", n)
    num = float(m.group(1)) if m else 0.0
    if n in ("Start", "Bänk"):
        return None
    if n.startswith("Implied"):
        return f"Laget väntas göra ca {abs(num):.0f} poäng enligt matchens totalodds"
    if n.startswith("Blowout"):
        return "Matchen väntas bli ojämn, så risk att spelaren får mindre speltid i slutet"
    if n.startswith("3-på-4"):
        return "Tredje matchen på fyra dagar, tröttare ben"
    if n.startswith("B2B"):
        return "Back-to-back, spelade igår, tröttare ben"
    if n.startswith("Vila"):
        return f"Välvilad ({abs(num):.0f} dagars vila)"
    if n.startswith("USG"):
        return "Spelar mer av lagets anfall på sistone" if num >= 0 else "Spelar mindre av lagets anfall på sistone"
    if n.startswith("H2H"):
        return "Har historiskt gått bra mot det här laget" if num >= 0 else "Har historiskt gått sämre mot det här laget"
    if n.startswith("Pace"):
        return "Snabbt matchtempo ger fler chanser" if num >= 0 else "Långsamt matchtempo ger färre chanser"
    if n.startswith("DvP"):
        return "Motståndaren släpper till mycket mot hans position" if num >= 0 else "Motståndaren är stark mot hans position"
    if n.startswith("Skade-bump"):
        return "Extra minuter eftersom lagkamrater saknas"
    if "Själv GTD" in n:
        return "OBS: spelaren själv är GTD (osäker att spela)"
    if n.startswith("GTD:"):
        return f"OBS: lagkamrat osäker ({n[4:].strip()})"
    if n.startswith("Motst. DefRtg"):
        return "Motståndarens försvar är försvagat av en frånvaro"
    return n


def explain_bet(
    *,
    proj,
    summary: dict,
    market: str,
    side: str,
    line: float,
    best_odds: float,
    win_p: float,
    push_p: float,
    implied: float,
    market_p: float | None,
    ev: float,
    raw_ev: float,
    lineup_warning: bool,
    lineup_status: str = "",
) -> str:
    """Bygger en läsbar förklaring till varför spelet är värde."""
    label = MARKET_LABELS_SV.get(market, market)
    side_sv = "ÖVER" if side.lower() == "over" else "UNDER"
    mean = float(proj.means[market])
    parts: list[str] = []
    diff = mean - float(line)
    parts.append(
        f"Modellen räknar med {mean:.1f} {label.lower()} mot linjen {line:g} "
        f"({abs(diff):.1f} {'över' if diff >= 0 else 'under'} linjen), därför {side_sv}."
    )
    l5_keys = {"PTS": "pts_l5", "REB": "reb_l5", "AST": "ast_l5"}
    try:
        comps = MARKET_COMPONENTS.get(market, (market,))
        l5 = sum(float(summary[l5_keys[c]]) for c in comps)
        parts.append(f"Snitt senaste 5 matcherna: {l5:.1f}.")
    except Exception:
        pass
    role = "startar" if proj.is_starter else "kommer från bänken"
    parts.append(f"Spelaren {role} och väntas spela ca {proj.min_proj:.0f} minuter.")
    if lineup_status:
        parts.append(f"Lineup (Rotowire): {lineup_status}.")
    non_push = max(1e-9, 1.0 - push_p)
    eff = win_p / non_push
    prob_txt = f"Sannolikhet för {side_sv}: {eff * 100:.0f} % enligt modellen (blandad med marknaden)"
    if market_p is not None:
        prob_txt += f", Unibets egen bedömning ca {market_p * 100:.0f} %"
    prob_txt += f". Oddset {best_odds:.2f} kräver bara {implied * 100:.0f} % för att gå runt, vilket ger ca {ev * 100:+.1f} % värde."
    parts.append(prob_txt)
    reasons = [r for r in (_explain_note(x) for x in proj.factor_notes) if r]
    if reasons:
        parts.append("Faktorer: " + "; ".join(reasons) + ".")
    if lineup_warning or abs(raw_ev) >= 0.25:
        parts.append("Varning: modellen avviker mycket från marknaden. Dubbelkolla startfemma och sena skador innan du spelar.")
    return " ".join(parts)


def _compute_confidence_weight(summary: dict, has_two_sided_market: bool) -> float:
    """Hur mycket vi litar på modellen vs marknadens deviggade odds (Bayesian shrinkage).

    Även erfarna kvantmodeller blandar alltid sin sannolikhet med marknadens pris
    eftersom marknaden känner till sena startfemme-/skade-/coachingbeslut.
    """
    n_curr = int(summary.get("games_curr_season_team", summary.get("games_played", 0)))
    min_std = float(summary.get("min_std", 4.5))
    is_starter = bool(summary.get("is_starter", 0))

    w = 0.42
    w += min(0.14, n_curr / 20.0 * 0.14)
    if is_starter:
        w += 0.06
    if min_std <= 3.5:
        w += 0.04
    elif min_std >= 5.8:
        w -= 0.08
    if not has_two_sided_market:
        return 1.0
    return float(max(0.32, min(0.62, w)))


def _quality_grade(adj_ev: float, is_starter: int, games_played: int, min_std: float, lineup_warning: bool) -> str:
    if lineup_warning:
        return "C"
    score = 0.0
    score += min(4.0, adj_ev * 40.0)
    if is_starter:
        score += 1.5
    if games_played >= 15:
        score += 1.0
    if min_std <= 4.0:
        score += 1.0
    if score >= 5.6:
        return "A+"
    if score >= 4.2:
        return "A"
    return "B"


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
    dtd_by_team: dict[str, list[str]] | None = None,
    shrink_to_market: bool = False,
    max_per_player: int | None = None,
    min_games_filter: int = 0,
    min_minutes_filter: float = 0.0,
    lineups: dict | None = None,
) -> tuple[list[ValueBet], list[str]]:
    """Skannar odds mot modellens simuleringar med starters, Vegas total/spread, DvP, skador & valfri marknadskrympning."""
    if odds_df.empty:
        return [], ["Inga oddsrader att skanna."]

    gdate = pd.Timestamp(game_date)
    logs = game_logs if pd.api.types.is_datetime64_any_dtype(game_logs["game_date"]) else game_logs.assign(game_date=pd.to_datetime(game_logs["game_date"]))
    team_ctx = compute_team_context(logs, as_of_date=gdate)
    league_corr = estimate_league_rate_correlation(logs, as_of_date=gdate)
    dvp_ctx = compute_defense_vs_position(logs, pos_map=pos_map, as_of_date=gdate) if pos_map else None
    starter_ids = detect_projected_starters(logs, as_of_date=gdate)
    lineup_out_norm: dict[str, set[str]] = {}
    bench_ids: set[int] = set()
    if lineups:
        # Rotowires startfemmor går före minutbaserad gissning, per lag (kräver att vi hittar minst 4 av 5)
        id_by_norm = {
            normalize_player_name(str(n)): int(pid)
            for n, pid in logs.drop_duplicates("player_name")[["player_name", "player_id"]].itertuples(index=False)
        }
        team_by_id = logs.sort_values("game_date").groupby("player_id")["team_abbr"].last()
        for team, lu in lineups.items():
            found = [id_by_norm[normalize_player_name(n)] for n in lu.starters if normalize_player_name(n) in id_by_norm]
            if len(found) >= 4:
                starter_ids = {pid for pid in starter_ids if team_by_id.get(pid) != team}
                starter_ids.update(found)
                bench_ids.update(int(pid) for pid, t in team_by_id.items() if t == team and int(pid) not in found)
            lineup_out_norm[team] = {normalize_player_name(n) for n in lu.out}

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
    projection_cache: dict[tuple[str, str, int, float | None, float], tuple[object | None, dict | None]] = {}
    opp_def_cache: dict[str, tuple[float, list[str]]] = {}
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

        # Vegas game total & team spread från Unibet SE:s listView (om tillgängligt)
        gt_raw = first.get("game_total")
        game_total = float(gt_raw) if pd.notna(gt_raw) and str(gt_raw).strip() != "" else None
        hs_raw = first.get("home_spread")
        team_spread = None
        if pd.notna(hs_raw) and str(hs_raw).strip() != "":
            hs = float(hs_raw)
            team_spread = hs if is_home == 1 else -hs

        p_key = normalize_player_name(str(player_name))
        cache_key = (p_key, opp_abbr, is_home, min_override, usage_bump)
        if cache_key not in projection_cache:
            player_df = by_player_norm.get(p_key)
            if player_df is None:
                matches = [k for k in by_player_norm if p_key in k]
                if len(matches) == 1:
                    player_df = by_player_norm[matches[0]]
                    p_key = matches[0]
                elif len(matches) > 1:
                    warnings.append(f"Flertydigt spelarnamn {player_name!r}")
                    player_df = None

            proj = None
            summary = None
            if player_df is not None:
                summary = build_player_history_summary(player_df, game_date=gdate, starter_ids=starter_ids, bench_ids=bench_ids or None)
                if summary is not None:
                    inj_adj = None
                    p_team = latest_team_norm.get(p_key, "")
                    if out_by_team:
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
                    # Motståndarens skadejusterade Defensive Rating (on/off för motståndarens starters)
                    opp_def_mult, opp_def_notes = 1.0, []
                    if out_by_team and opp_abbr in out_by_team:
                        if opp_abbr not in opp_def_cache:
                            opp_def_cache[opp_abbr] = estimate_opponent_def_adjustment(
                                game_logs=logs,
                                opp_abbr=opp_abbr,
                                opp_out_players=out_by_team[opp_abbr],
                                as_of_date=gdate,
                            )
                        opp_def_mult, opp_def_notes = opp_def_cache[opp_abbr]

                    # GTD / Day-To-Day-flaggor (spelaren själv eller lagkamrater)
                    gtd_notes: list[str] = []
                    if dtd_by_team and p_team in dtd_by_team:
                        self_norm = normalize_player_name(summary["player_name"])
                        for dtd_name in dtd_by_team[p_team]:
                            if normalize_player_name(dtd_name) == self_norm:
                                gtd_notes.insert(0, "⚠ Själv GTD")
                            else:
                                gtd_notes.append(f"GTD: {dtd_name}")

                    h2h_factors = compute_player_h2h_factors(player_df, opp_abbr=opp_abbr, game_date=gdate)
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
                        game_total=game_total,
                        team_spread=team_spread,
                        h2h_factors=h2h_factors,
                        opp_def_mult=opp_def_mult,
                        opp_def_notes=opp_def_notes,
                        gtd_notes=gtd_notes,
                    )
            projection_cache[cache_key] = (proj, summary)

        proj, summary = projection_cache[cache_key]
        if proj is None or summary is None:
            warnings.append(f"Hoppade över {player_name} ({market} {line}): saknar tillräcklig historik.")
            continue

        # Strikt kvalitetsfilter för spelare med för få matcher eller för liten roll
        if summary["games_played"] < min_games_filter or proj.min_proj < min_minutes_filter:
            continue

        # Beräkna skarp referenssannolikhet om t.ex. Pinnacle finns i datan
        sharp_grp = grp[grp["bookmaker"].isin(sharp_set)]
        sharp_probs: dict[str, float] = {}
        if not sharp_grp.empty:
            srow = sharp_grp.iloc[0]
            if pd.notna(srow.get("over_odds")) and pd.notna(srow.get("under_odds")):
                po, pu, _ = devig_multiplicative(float(srow["over_odds"]), float(srow["under_odds"]))
                sharp_probs = {"over": po, "under": pu}

        playable = grp[grp["bookmaker"].isin(allowed_set)]
        if playable.empty:
            continue

        # Devigga spelbara bolagets tvåvägsodds för Bayesian marknadskrympning
        market_probs: dict[str, float] = {}
        first_play = playable.iloc[0]
        if pd.notna(first_play.get("over_odds")) and pd.notna(first_play.get("under_odds")):
            o1, u1 = float(first_play["over_odds"]), float(first_play["under_odds"])
            if o1 > 1.0 and u1 > 1.0:
                po_m, pu_m, _ = devig_multiplicative(o1, u1)
                market_probs = {"over": po_m, "under": pu_m}

        p_over_raw = proj.prob_over(market, float(line))
        p_under_raw = proj.prob_under(market, float(line))
        p_push = proj.prob_push(market, float(line))

        lineup_status = ""
        if lineups:
            _lu = lineups.get(proj.team_abbr)
            if _lu is not None:
                _pn = normalize_player_name(proj.player_name)
                if _pn in lineup_out_norm.get(proj.team_abbr, set()):
                    continue  # Rotowire: spelaren är Out, inget spel
                _starts = any(normalize_player_name(n) == _pn for n in _lu.starters)
                _kind = "bekräftad" if _lu.confirmed else "väntad"
                lineup_status = f"{'Startar' if _starts else 'Bänk'} ({_kind} lineup)"
                _q = _lu.starter_status.get(_pn) or next((st for n, st in _lu.questionable if normalize_player_name(n) == _pn), "")
                if _q:
                    lineup_status += f", osäker: {_q}"

        for side, col, raw_win_p in (("over", "over_odds", p_over_raw), ("under", "under_odds", p_under_raw)):
            valid = playable[playable[col].notna() & (pd.to_numeric(playable[col], errors="coerce") > 1.0)].copy()
            if valid.empty:
                continue
            valid[col] = valid[col].astype(float)
            valid = valid.sort_values(col, ascending=False)
            best_row = valid.iloc[0]
            best_odds = float(best_row[col])
            best_book = _format_book_label(str(best_row["bookmaker"]))

            ref_market_p = sharp_probs.get(side) if side in sharp_probs else market_probs.get(side)
            if shrink_to_market and ref_market_p is not None:
                w_mod = _compute_confidence_weight(summary, has_two_sided_market=True)
                non_push = max(1e-9, 1.0 - p_push)
                eff_raw = raw_win_p / non_push
                eff_blended = w_mod * eff_raw + (1.0 - w_mod) * ref_market_p
                win_p = eff_blended * non_push
            else:
                w_mod = 1.0
                win_p = raw_win_p

            raw_ev = expected_value(raw_win_p, best_odds, push_prob=p_push)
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

            # Om råmodellens avvikelse från marknaden är extrem -> varningsflagga för sen skada/rolländring
            lineup_warning = abs(raw_ev) >= 0.25

            if ev < min_ev_pct:
                continue

            compared = ", ".join(
                f"{_format_book_label(str(r['bookmaker']))}:{float(r[col]):.2f}"
                for _, r in valid.iterrows()
            )
            rec_units = ev_to_units(ev, min_units=0.5, max_units=3.0)
            if lineup_warning:
                rec_units = min(rec_units, 0.5)
            unit_value = bankroll * 0.01  # 1u = 1% av bankrullen
            grade = _quality_grade(ev, proj.is_starter, proj.games_played, proj.min_std, lineup_warning)
            reasons = " • ".join(proj.factor_notes)
            explanation = explain_bet(
                proj=proj,
                summary=summary,
                market=market,
                side=side,
                line=float(line),
                best_odds=best_odds,
                win_p=win_p,
                push_p=p_push,
                implied=imp,
                market_p=ref_market_p,
                ev=ev,
                raw_ev=raw_ev,
                lineup_warning=lineup_warning,
                lineup_status=lineup_status,
            )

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
                    sharp_prob=sharp_probs.get(side) or market_probs.get(side),
                    edge_pct=edge,
                    ev_pct=ev,
                    kelly_pct=k_pct,
                    suggested_stake=round(unit_value * rec_units, 0),
                    recommended_units=rec_units,
                    books_compared=compared,
                    min_proj=round(proj.min_proj, 1),
                    games_played=proj.games_played,
                    raw_model_prob=raw_win_p,
                    raw_ev_pct=raw_ev,
                    is_starter=proj.is_starter,
                    quality_grade=grade,
                    reasons=reasons,
                    explanation=explanation,
                    lineup_status=lineup_status,
                    lineup_warning=lineup_warning,
                    model_weight=round(w_mod, 2),
                )
            )

    # Jämn rankning (ingen klippa): justerat värde, men ju mer råmodellen avviker från marknaden
    # utöver 20 % desto mer misstänkt (oftast modellfel/rolländring) -> dras ner kontinuerligt.
    # Bänkspelare är volatilare och dras ner något. Ett spel hoppar därför aldrig plötsligt i listan.
    def _rank(b: ValueBet) -> float:
        penalty = 1.0 * max(0.0, abs(b.raw_ev_pct) - 0.20)
        if not b.is_starter:
            penalty += 0.02
        return b.ev_pct - penalty

    # Kvalitetsnivå först (A+ > A > B > C/varning), sedan jämn rank inom nivån.
    _tier = {"A+": 0, "A": 1, "B": 2, "C": 3}
    results.sort(key=lambda x: (_tier.get(x.quality_grade, 3), -_rank(x)))

    # Max N bästa spel per spelare (undviker att samma spelare tar 4 rader i tabellen!)
    if max_per_player is not None and max_per_player > 0:
        deduped: list[ValueBet] = []
        counts: dict[str, int] = {}
        for bet in results:
            k = normalize_player_name(bet.player_name)
            if counts.get(k, 0) < max_per_player:
                deduped.append(bet)
                counts[k] = counts.get(k, 0) + 1
        results = deduped

    return results, warnings
