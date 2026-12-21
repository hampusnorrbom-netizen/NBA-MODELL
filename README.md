# NBA-modell (Player Props +EV)

Python-modell + lokalt webbgränssnitt för att projicera NBA player props och hitta spelvärde (`+EV`) för:
- **Enskilda marknader:** `PTS`, `REB`, `AST`
- **Kombinerade marknader:** `PRA`, `PR`, `PA`, `RA`
- **Spelbolag (line shopping):** `Bet365`, `Betsson`, `Unibet`, `BetMGM` (plus valfri skarp referens som `Pinnacle`)

## Vad modellen innehåller
1. **Läckagefri historik & DvP (`features.py`):** EWMA/säsongsminuter, per-minut-rates, överdispersion (Fano-faktor), back-to-back, tempo (`pace`), totalt försvar **och positionsspecifikt försvar (DvP mot G/F/C)** — alltid strikt före matchdatum.
2. **Dagens matcher & skade-bumps (`live_context.py`):** Hämtar dagens NBA-matcher och aktuell skaderapport från ESPN:s publika API, och beräknar data-drivna **minut- och usage-bumps** (on/off-splittar + rollbaserad prior) när lagkamrater är `Out`.
3. **Korrelerad Monte Carlo-simulering (`model.py`):** Minutprojektion → diskreta, högerskeva utfall (Gamma-Poisson) med Gaussian copula så korrelationen mellan `PTS`, `REB` och `AST` bevaras i `PRA`, `PR`, `PA` och `RA`.
4. **Live-odds från dina spelbolag (`odds_sources.py`):**
   - **Unibet Sverige (gratis & live):** hämtas direkt via Kambi:s publika offering JSON (`--source unibet`) för alla 7 marknader (`PTS, REB, AST, PRA, PR, PA, RA`).
   - **Bet365, Betsson, BetMGM:** har inga fria publika API:er utan anti-bot/inloggning. De kan antingen hämtas automatiskt med API-nyckel via **Odds-API.io** (`ODDS_API_IO_KEY` i `.env`) / **The Odds API** (`ODDS_API_KEY` i `.env`), eller matas in snabbt i webbgränssnittet / [data/odds_input.csv](data/odds_input.csv).
5. **Lokalt webbgränssnitt (`web.py`):** Startas med `uv run nba-modell web` (`http://127.0.0.1:8000`) — allt i en dashboard: live-skanner, dagens matcher & skador, spelarprojektion med DvP & EV-kalkylator, backtest och spel-logg med ROI/CLV.

## Snabbstart

```bash
# 1. Installera miljö (Python 3.11+ via uv)
uv sync --extra dev

# 2. Hämta 2025-26 + 2026-27 game logs och alla spelarpositioner (DvP)
uv run nba-modell fetch

# 3. Starta lokalt webbgränssnitt
uv run nba-modell web

# 4. (Eller kör direkt i terminalen!)
uv run nba-modell slate
uv run nba-modell scan --source unibet --with-injuries
uv run nba-modell predict --player "Nikola Jokic" --opp PHX --market PRA --line 49.5 --with-injuries
uv run nba-modell backtest --days 20

# 5. CSV / tredjeparts-API för Bet365, Betsson, BetMGM m.fl.
uv run nba-modell scan --source csv --csv data/odds_input.csv --with-injuries
uv run nba-modell scan --source odds-api-io --with-injuries   # kräver ODDS_API_IO_KEY i .env
uv run nba-modell scan --source odds-api --with-injuries       # kräver ODDS_API_KEY i .env
```

## Logga spel och följ CLV / ROI

```bash
uv run nba-modell log-bet --player "Nikola Jokic" --market PRA --side over --line 49.5 --book Betsson --odds 1.92 --stake 200 --model-prob 0.56
uv run nba-modell settle --id 1 --actual 53 --closing-odds 1.84
uv run nba-modell summary
```

## Tester

```bash
uv run pytest
```
