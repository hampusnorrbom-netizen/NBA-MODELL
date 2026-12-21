"""Kommandoradsgränssnitt (CLI) för NBA betting-modellen."""

from __future__ import annotations

import argparse
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from .backtest import run_walk_forward_backtest
from .config import (
    ALL_MARKETS,
    DB_PATH,
    DEFAULT_BANKROLL,
    DEFAULT_BOOKMAKERS,
    DEFAULT_KELLY_FRACTION,
    DEFAULT_MAX_STAKE_PCT,
    DEFAULT_MIN_EV_PCT,
    DEFAULT_ODDS_CSV,
    DEFAULT_SIMULATIONS,
    SUPPORTED_BOOKMAKERS,
    normalize_bookmaker,
    normalize_market,
)
from .data_fetcher import generate_demo_game_logs, sync_positions, sync_seasons
from .db import (
    insert_bet,
    load_game_logs,
    load_player_pos_map,
    load_tracked_bets,
    save_odds_snapshots,
    settle_bet,
    upsert_game_logs,
)
from .ev import scan_for_value
from .live_context import (
    estimate_absence_adjustment,
    fetch_injury_report,
    fetch_todays_games,
    group_out_players_by_team,
)
from .model import project_player
from .odds_sources import (
    fetch_odds_api_io_props,
    fetch_the_odds_api_props,
    fetch_unibet_se_props,
    load_odds_csv,
    odds_df_to_snapshots,
    resolve_matchup_from_logs,
    write_sample_odds_csv,
)

console = Console()


def _load_env() -> None:
    load_dotenv()


def _cmd_fetch(args: argparse.Namespace) -> None:
    seasons = args.seasons if args.seasons else None
    console.print("[cyan]Hämtar NBA game logs via nba_api...[/cyan]")
    counts = sync_seasons(seasons=seasons, db_path=args.db, include_previous=not args.only_current)
    for season, n in counts.items():
        console.print(f"  [green]{season}[/green]: {n} spelarrader sparade i {args.db}")
    if not args.skip_positions:
        pos_n = sync_positions(db_path=args.db)
        console.print(f"  [green]Positioner (DvP)[/green]: {pos_n} spelarprofiler sparade i {args.db}")


def _cmd_slate(args: argparse.Namespace) -> None:
    games = fetch_todays_games(target_date=args.date)
    injuries = fetch_injury_report()
    gt = Table(title=f"NBA-matcher ({len(games)})", show_header=True, header_style="bold cyan")
    for col in ("Borta", "Hemma", "Datum", "Status"):
        gt.add_column(col)
    for g in games:
        gt.add_row(f"{g.away_team} ({g.away_name})", f"{g.home_team} ({g.home_name})", g.game_date, g.status)
    console.print(gt)

    out_inj = [i for i in injuries if i.is_out]
    if args.team:
        out_inj = [i for i in out_inj if i.team_abbr == args.team.upper()]
    it = Table(title=f"Spelare listade Out ({len(out_inj)})", show_header=True, header_style="bold red")
    for col in ("Lag", "Spelare", "Status", "Kommentar"):
        it.add_column(col)
    for i in out_inj[:40]:
        it.add_row(i.team_abbr, i.player_name, i.status, i.comment[:70])
    console.print(it)


def _cmd_web(args: argparse.Namespace) -> None:
    import uvicorn

    from .web import create_app

    app = create_app(db_path=args.db)
    console.print(f"[green]Startar webbgränssnitt på http://{args.host}:{args.port}[/green]")
    uvicorn.run(app, host=args.host, port=args.port)


def _cmd_predict(args: argparse.Namespace) -> None:
    logs = load_game_logs(args.db)
    if logs.empty:
        console.print("[red]Ingen data i databasen.[/red] Kör `nba-modell fetch` eller `nba-modell demo` först.")
        return

    gdate = args.date or datetime.now().strftime("%Y-%m-%d")
    pos_map = load_player_pos_map(args.db)
    inj_adj = None
    if args.with_injuries:
        from .config import normalize_player_name

        p_norm = normalize_player_name(args.player)
        p_rows = logs[logs["player_name"].map(normalize_player_name).str.contains(p_norm, regex=False, na=False)]
        if not p_rows.empty:
            p_team = str(p_rows.sort_values("game_date")["team_abbr"].iloc[-1])
            p_name_full = str(p_rows.sort_values("game_date")["player_name"].iloc[-1])
            out_by_team = group_out_players_by_team(fetch_injury_report())
            if out_by_team.get(p_team):
                inj_adj = estimate_absence_adjustment(logs, p_name_full, p_team, out_by_team[p_team], as_of_date=gdate)

    proj = project_player(
        game_logs=logs,
        player_name=args.player,
        opp_abbr=args.opp,
        game_date=gdate,
        is_home=0 if args.away else 1,
        n_sims=args.sims,
        minutes_override=args.minutes,
        usage_bump=args.usage_bump,
        pos_map=pos_map,
        injury_adjustment=inj_adj,
    )
    if proj is None:
        console.print(f"[red]Hittade inte tillräcklig historik för {args.player!r}.[/red]")
        return

    venue = "Hemma" if proj.is_home else "Borta"
    table = Table(
        title=f"{proj.player_name} ({proj.team_abbr} vs {proj.opp_abbr}, {venue}, Pos {proj.pos_group}) — {proj.min_proj:.1f} min proj ({proj.games_played} matcher)",
        show_header=True,
        header_style="bold cyan",
    )
    table.add_column("Marknad")
    table.add_column("Snitt", justify="right")
    table.add_column("Std", justify="right")
    table.add_column("P25", justify="right")
    table.add_column("Median", justify="right")
    table.add_column("P75", justify="right")
    if args.line is not None and args.market:
        table.add_column(f"P(Över {args.line})", justify="right")
        table.add_column("Fair Över", justify="right")

    import numpy as np

    target_market = normalize_market(args.market) if args.market else None
    for m in ALL_MARKETS:
        arr = proj.samples[m]
        p25, p50, p75 = np.percentile(arr, [25, 50, 75])
        row = [m, f"{proj.means[m]:.1f}", f"{proj.stds[m]:.1f}", f"{p25:.1f}", f"{p50:.1f}", f"{p75:.1f}"]
        if args.line is not None and target_market:
            if m == target_market:
                po = proj.prob_over(m, args.line)
                fair = 1.0 / max(1e-6, po)
                row += [f"{po * 100:.1f}%", f"{fair:.2f}"]
            else:
                row += ["-", "-"]
        table.add_row(*row)
    console.print(table)
    if proj.dvp_factors:
        console.print(
            f"[dim]DvP mot {proj.pos_group}: PTS {proj.dvp_factors.get('PTS', 1.0):.3f} | "
            f"REB {proj.dvp_factors.get('REB', 1.0):.3f} | AST {proj.dvp_factors.get('AST', 1.0):.3f} | "
            f"Pace {proj.dvp_factors.get('PACE', 1.0):.3f}[/dim]"
        )
    for note in proj.injury_notes:
        console.print(f"[yellow]Skade-bump:[/yellow] {note}")


def _print_value_bets(bets: list, warnings: list[str], title: str) -> None:
    if warnings:
        for w in warnings[:8]:
            console.print(f"[yellow]Obs:[/yellow] {w}")
    if not bets:
        console.print("[yellow]Inga +EV-spel hittades över vald tröskel.[/yellow]")
        return

    table = Table(title=title, show_header=True, header_style="bold green")
    table.add_column("Spelare")
    table.add_column("Match")
    table.add_column("Marknad")
    table.add_column("Spel", justify="center")
    table.add_column("Bästa bolag", style="bold")
    table.add_column("Odds", justify="right")
    table.add_column("Fair", justify="right")
    table.add_column("Snitt", justify="right")
    table.add_column("P(vinst)", justify="right")
    table.add_column("EV%", justify="right", style="bold green")
    table.add_column("Insats", justify="right")
    table.add_column("Jämförda bolag")

    for b in bets:
        table.add_row(
            b.player_name,
            f"{b.team}/{b.opp}",
            b.market,
            f"{b.side} {b.line:.1f}",
            b.best_book,
            f"{b.best_odds:.2f}",
            f"{b.fair_odds:.2f}",
            f"{b.model_mean:.1f}",
            f"{b.model_prob * 100:.1f}%",
            f"+{b.ev_pct * 100:.1f}%",
            f"{b.suggested_stake:.0f} kr",
            b.books_compared,
        )
    console.print(table)


def _cmd_scan(args: argparse.Namespace) -> None:
    logs = load_game_logs(args.db)
    if logs.empty:
        console.print("[red]Ingen data i databasen.[/red] Kör `nba-modell fetch` eller `nba-modell demo` först.")
        return

    if args.source == "unibet":
        console.print("[cyan]Hämtar live NBA player props gratis från Unibet Sverige (Kambi public JSON)...[/cyan]")
        odds_df, meta = fetch_unibet_se_props()
        odds_df = resolve_matchup_from_logs(odds_df, logs)
        console.print(
            f"  Matcher: {meta['events_queried']} ({meta['events_with_props']} med props) | Oddsrader: {meta['rows_found']}"
        )
        source_label = "unibet-se-kambi"
    elif args.source == "odds-api-io":
        console.print("[cyan]Hämtar live player props från Odds-API.io (Bet365/BetMGM/Unibet/Betsson)...[/cyan]")
        odds_df, meta = fetch_odds_api_io_props()
        odds_df = resolve_matchup_from_logs(odds_df, logs)
        console.print(f"  Matcher: {meta['events_queried']} | Oddsrader: {meta['rows_found']}")
        source_label = "odds-api-io"
    elif args.source == "odds-api":
        console.print("[cyan]Hämtar live player props från The Odds API v4...[/cyan]")
        odds_df, meta = fetch_the_odds_api_props()
        odds_df = resolve_matchup_from_logs(odds_df, logs)
        console.print(
            f"  Matcher: {meta['events_queried']} | Oddsrader: {meta['rows_found']} | Kvarvarande kvot: {meta['requests_remaining']}"
        )
        source_label = "the-odds-api"
    else:
        csv_path = Path(args.csv)
        if not csv_path.exists():
            console.print(f"[red]Hittade inte {csv_path}.[/red] Skapar exempelmall...")
            write_sample_odds_csv(csv_path)
            console.print(f"Fyll i {csv_path} med linor från Bet365/Betsson/Unibet/BetMGM och kör igen.")
            return
        odds_df = load_odds_csv(csv_path)
        source_label = f"csv:{csv_path.name}"

    if not args.no_snapshot and not odds_df.empty:
        saved = save_odds_snapshots(odds_df_to_snapshots(odds_df, source=source_label), db_path=args.db)
        console.print(f"[dim]Loggade {saved} odds-snapshots till {args.db}.[/dim]")

    pos_map = load_player_pos_map(args.db)
    out_by_team = None
    if args.with_injuries:
        try:
            out_by_team = group_out_players_by_team(fetch_injury_report())
            console.print(f"[dim]Skaderapport laddad ({sum(len(v) for v in out_by_team.values())} Out-spelare).[/dim]")
        except Exception as exc:
            console.print(f"[yellow]Kunde inte hämta skaderapport:[/yellow] {exc}")

    gdate = args.date or datetime.now().strftime("%Y-%m-%d")
    bankroll = args.bankroll or float(os.getenv("BANKROLL", DEFAULT_BANKROLL))
    kelly = args.kelly if args.kelly is not None else float(os.getenv("KELLY_FRACTION", DEFAULT_KELLY_FRACTION))
    min_ev = args.min_ev if args.min_ev is not None else float(os.getenv("MIN_EV_PCT", DEFAULT_MIN_EV_PCT))
    max_stake = float(os.getenv("MAX_STAKE_PCT", DEFAULT_MAX_STAKE_PCT))

    bets, warnings = scan_for_value(
        game_logs=logs,
        odds_df=odds_df,
        game_date=gdate,
        bankroll=bankroll,
        kelly_fraction=kelly,
        max_stake_pct=max_stake,
        min_ev_pct=min_ev,
        allowed_books=DEFAULT_BOOKMAKERS,
        n_sims=args.sims,
        pos_map=pos_map,
        out_by_team=out_by_team,
    )
    _print_value_bets(
        bets,
        warnings,
        title=f"Spelvärde (+EV >= {min_ev * 100:.1f}%) — Bankrulle {bankroll:.0f} kr ({kelly:.2f}x Kelly)",
    )


def _cmd_backtest(args: argparse.Namespace) -> None:
    logs = load_game_logs(args.db)
    if logs.empty:
        console.print("[red]Ingen data i databasen.[/red] Kör `nba-modell fetch` eller `nba-modell demo` först.")
        return

    pos_map = None if args.no_dvp else load_player_pos_map(args.db)
    dvp_lbl = "med DvP" if pos_map else "utan DvP"
    console.print(f"[cyan]Kör strikt walk-forward backtest (noll dataläckage, {dvp_lbl})...[/cyan]")
    detail, metrics = run_walk_forward_backtest(
        game_logs=logs,
        min_player_games=args.min_games,
        max_eval_dates=args.days,
        max_players_per_date=args.max_players,
        n_sims=args.sims,
        pos_map=pos_map,
    )
    if not metrics:
        console.print("[yellow]Inga observationer utvärderades.[/yellow]")
        return

    table = Table(title=f"Walk-forward backtest ({len(detail)} spelar-matcher)", show_header=True, header_style="bold magenta")
    table.add_column("Marknad")
    table.add_column("MAE", justify="right")
    table.add_column("RMSE", justify="right")
    table.add_column("Bias", justify="right")
    table.add_column("Brier", justify="right")
    table.add_column("LogLoss", justify="right")
    table.add_column("Snitt P(Ö)", justify="right")
    table.add_column("Faktisk Ö%", justify="right")
    table.add_column("Träff P>=55%", justify="right")

    for m in metrics:
        hit_str = f"{m.hit_rate_over_55 * 100:.1f}% (n={m.n_over_55})" if m.hit_rate_over_55 is not None else "-"
        table.add_row(
            m.market,
            f"{m.mae:.2f}",
            f"{m.rmse:.2f}",
            f"{m.bias:+.2f}",
            f"{m.brier_score:.4f}",
            f"{m.log_loss:.4f}",
            f"{m.avg_pred_over_prob * 100:.1f}%",
            f"{m.actual_over_rate * 100:.1f}%",
            hit_str,
        )
    console.print(table)


def _cmd_log_bet(args: argparse.Namespace) -> None:
    bet_id = insert_bet(
        {
            "placed_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "game_date": args.date or datetime.now().strftime("%Y-%m-%d"),
            "player_name": args.player,
            "market": normalize_market(args.market),
            "side": args.side.lower(),
            "line": args.line,
            "bookmaker": normalize_bookmaker(args.book),
            "odds": args.odds,
            "model_prob": args.model_prob,
            "fair_odds": round(1.0 / args.model_prob, 3) if args.model_prob else None,
            "ev_pct": (args.model_prob * (args.odds - 1.0) - (1.0 - args.model_prob)) if args.model_prob else None,
            "stake": args.stake,
            "closing_odds": args.closing_odds,
            "actual_stat": None,
            "result": "pending",
            "profit": None,
        },
        db_path=args.db,
    )
    console.print(f"[green]Loggade spel #{bet_id}[/green]: {args.player} {args.market.upper()} {args.side.upper()} {args.line} @ {args.odds:.2f} ({args.book})")


def _cmd_settle(args: argparse.Namespace) -> None:
    updated = settle_bet(args.id, actual_stat=args.actual, closing_odds=args.closing_odds, db_path=args.db)
    console.print(
        f"[green]Rättade spel #{updated['id']}[/green]: {updated['result'].upper()} | Vinst/Förlust: {updated['profit']:+.2f} kr"
    )


def _cmd_summary(args: argparse.Namespace) -> None:
    df = load_tracked_bets(args.db)
    if df.empty:
        console.print("[yellow]Inga loggade spel ännu.[/yellow]")
        return
    settled = df[df["result"].isin(["win", "loss", "push"])]
    total_staked = float(settled["stake"].sum()) if not settled.empty else 0.0
    total_profit = float(settled["profit"].sum()) if not settled.empty else 0.0
    roi = (total_profit / total_staked * 100.0) if total_staked > 0 else 0.0
    console.print(
        f"Totalt loggade: {len(df)} | Rättade: {len(settled)} | Omsatt: {total_staked:.0f} kr | "
        f"Resultat: {total_profit:+.2f} kr | ROI: {roi:+.2f}%"
    )
    clv_df = df[df["closing_odds"].notna() & (df["closing_odds"] > 1.0)]
    if not clv_df.empty:
        avg_clv = ((clv_df["odds"] / clv_df["closing_odds"]) - 1.0).mean() * 100.0
        console.print(f"Genomsnittlig CLV (vs stängningsodds, n={len(clv_df)}): {avg_clv:+.2f}%")

    table = Table(show_header=True, header_style="bold cyan")
    for col in ("ID", "Datum", "Spelare", "Marknad", "Spel", "Bolag", "Odds", "Stäng.", "Insats", "Utfall", "V/F"):
        table.add_column(col)
    for _, r in df.head(25).iterrows():
        book_lbl = SUPPORTED_BOOKMAKERS.get(str(r["bookmaker"]), str(r["bookmaker"]))
        table.add_row(
            str(r["id"]),
            str(r["game_date"]),
            str(r["player_name"]),
            str(r["market"]),
            f"{str(r['side']).upper()} {float(r['line']):.1f}",
            book_lbl,
            f"{float(r['odds']):.2f}",
            f"{float(r['closing_odds']):.2f}" if pd.notna(r["closing_odds"]) else "-",
            f"{float(r['stake']):.0f}",
            str(r["result"]).upper(),
            f"{float(r['profit']):+.0f}" if pd.notna(r["profit"]) else "-",
        )
    console.print(table)


def _cmd_demo(args: argparse.Namespace) -> None:
    """Kör komplett offline-demo med syntetisk data (rör aldrig din riktiga databas)."""
    demo_db = Path(args.demo_db)
    demo_csv = Path(args.demo_csv)
    console.print("[cyan]Skapar syntetisk NBA-demodata (för offline-test)...[/cyan]")
    demo_logs = generate_demo_game_logs(seed=42, n_games_per_team=40)
    upsert_game_logs(demo_logs, db_path=demo_db)
    write_sample_odds_csv(demo_csv)

    gdate = (pd.to_datetime(demo_logs["game_date"]).max() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    odds_df = load_odds_csv(demo_csv)
    bets, warnings = scan_for_value(
        game_logs=demo_logs,
        odds_df=odds_df,
        game_date=gdate,
        bankroll=10_000.0,
        kelly_fraction=0.25,
        min_ev_pct=0.02,
        n_sims=5000,
    )
    _print_value_bets(bets, warnings, title="DEMO (syntetisk data) — Exempel på EV-skanning över 4 bolag")

    _, metrics = run_walk_forward_backtest(
        game_logs=demo_logs,
        min_player_games=8,
        max_eval_dates=12,
        max_players_per_date=20,
        n_sims=2000,
    )
    table = Table(title="DEMO Walk-forward backtest (syntetisk data)", show_header=True, header_style="bold magenta")
    for col in ("Marknad", "MAE", "RMSE", "Bias", "Brier", "LogLoss"):
        table.add_column(col, justify="right" if col != "Marknad" else "left")
    for m in metrics:
        table.add_row(m.market, f"{m.mae:.2f}", f"{m.rmse:.2f}", f"{m.bias:+.2f}", f"{m.brier_score:.4f}", f"{m.log_loss:.4f}")
    console.print(table)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nba-modell",
        description="NBA player props (+EV) modell för PTS, REB, AST, PRA, PR, PA, RA",
    )
    parser.add_argument("--db", default=str(DB_PATH), help="Sökväg till SQLite-databas")
    sub = parser.add_subparsers(dest="command", required=True)

    p_fetch = sub.add_parser("fetch", help="Hämta NBA game logs & positioner från nba_api")
    p_fetch.add_argument("--seasons", nargs="*", help="Specifika säsonger, t.ex. 2025-26 2026-27")
    p_fetch.add_argument("--only-current", action="store_true", help="Hämta bara aktuell säsong")
    p_fetch.add_argument("--skip-positions", action="store_true", help="Hoppa över hämtning av positioner")
    p_fetch.set_defaults(func=_cmd_fetch)

    p_slate = sub.add_parser("slate", help="Visa dagens NBA-matcher och skaderapport (ESPN)")
    p_slate.add_argument("--date", help="Datum YYYY-MM-DD")
    p_slate.add_argument("--team", help="Filtrera skador på lag (t.ex. BOS)")
    p_slate.set_defaults(func=_cmd_slate)

    p_web = sub.add_parser("web", help="Starta lokalt webbgränssnitt")
    p_web.add_argument("--host", default="127.0.0.1")
    p_web.add_argument("--port", type=int, default=8000)
    p_web.set_defaults(func=_cmd_web)

    p_pred = sub.add_parser("predict", help="Projicera en spelare (PTS/REB/AST/PRA/PR/PA/RA)")
    p_pred.add_argument("--player", required=True)
    p_pred.add_argument("--opp", required=True, help="Motståndarlag (t.ex. BOS, LAL)")
    p_pred.add_argument("--away", action="store_true", help="Sätt om spelaren spelar borta")
    p_pred.add_argument("--date", help="Matchdatum YYYY-MM-DD (default idag)")
    p_pred.add_argument("--minutes", type=float, help="Manuell minutjustering")
    p_pred.add_argument("--usage-bump", type=float, default=1.0, help="Usage-faktor, t.ex. 1.08 vid skada")
    p_pred.add_argument("--with-injuries", action="store_true", help="Applicera live skade-bumps från ESPN")
    p_pred.add_argument("--market", help="Valfri marknad att beräkna över-sannolikhet för")
    p_pred.add_argument("--line", type=float, help="Valfri lina för över-sannolikhet")
    p_pred.add_argument("--sims", type=int, default=DEFAULT_SIMULATIONS)
    p_pred.set_defaults(func=_cmd_predict)

    p_scan = sub.add_parser("scan", help="Skanna odds från Bet365/Betsson/Unibet/BetMGM efter +EV")
    p_scan.add_argument("--source", choices=["csv", "unibet", "odds-api-io", "odds-api"], default="unibet")
    p_scan.add_argument("--csv", default=str(DEFAULT_ODDS_CSV))
    p_scan.add_argument("--date", help="Matchdatum YYYY-MM-DD")
    p_scan.add_argument("--bankroll", type=float)
    p_scan.add_argument("--kelly", type=float)
    p_scan.add_argument("--min-ev", type=float, help="Minsta EV som decimal, t.ex. 0.03 = 3%%")
    p_scan.add_argument("--sims", type=int, default=DEFAULT_SIMULATIONS)
    p_scan.add_argument("--with-injuries", action="store_true", help="Applicera live skade-bumps från ESPN")
    p_scan.add_argument("--no-snapshot", action="store_true", help="Spara inte odds-snapshot")
    p_scan.set_defaults(func=_cmd_scan)

    p_bt = sub.add_parser("backtest", help="Kör strikt walk-forward backtest")
    p_bt.add_argument("--days", type=int, default=20)
    p_bt.add_argument("--min-games", type=int, default=8)
    p_bt.add_argument("--max-players", type=int, default=40)
    p_bt.add_argument("--sims", type=int, default=2500)
    p_bt.add_argument("--no-dvp", action="store_true", help="Kör utan positionsspecifikt försvar (DvP)")
    p_bt.set_defaults(func=_cmd_backtest)

    p_log = sub.add_parser("log-bet", help="Logga ett lagt spel")
    p_log.add_argument("--player", required=True)
    p_log.add_argument("--market", required=True)
    p_log.add_argument("--side", choices=["over", "under"], required=True)
    p_log.add_argument("--line", type=float, required=True)
    p_log.add_argument("--book", required=True)
    p_log.add_argument("--odds", type=float, required=True)
    p_log.add_argument("--stake", type=float, required=True)
    p_log.add_argument("--model-prob", type=float)
    p_log.add_argument("--closing-odds", type=float)
    p_log.add_argument("--date")
    p_log.set_defaults(func=_cmd_log_bet)

    p_settle = sub.add_parser("settle", help="Rätta ett loggat spel")
    p_settle.add_argument("--id", type=int, required=True)
    p_settle.add_argument("--actual", type=float, required=True)
    p_settle.add_argument("--closing-odds", type=float)
    p_settle.set_defaults(func=_cmd_settle)

    p_sum = sub.add_parser("summary", help="Visa resultat, ROI och CLV för loggade spel")
    p_sum.set_defaults(func=_cmd_summary)

    p_demo = sub.add_parser("demo", help="Kör komplett offline-demo med syntetisk data")
    p_demo.add_argument("--demo-db", default="data/demo.db")
    p_demo.add_argument("--demo-csv", default="data/odds_input.csv")
    p_demo.set_defaults(func=_cmd_demo)

    return parser


def main(argv: list[str] | None = None) -> None:
    _load_env()
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
