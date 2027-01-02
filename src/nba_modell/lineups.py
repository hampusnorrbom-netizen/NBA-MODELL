"""Startfemmor och skadestatus per lag från Rotowires NBA-lineupsida (publik, server-renderad HTML)."""

from __future__ import annotations

import html as _html
import re
from dataclasses import dataclass, field

import requests

from .config import normalize_player_name

ROTOWIRE_LINEUPS_URL = "https://www.rotowire.com/basketball/nba-lineups.php"

_ABBR_FIX = {"GS": "GSW", "NO": "NOP", "NY": "NYK", "SA": "SAS", "UTAH": "UTA", "WSH": "WAS", "PHO": "PHX"}


@dataclass
class TeamLineup:
    team: str
    confirmed: bool = False
    starters: list[str] = field(default_factory=list)  # fullständiga namn, i positionsordning
    out: list[str] = field(default_factory=list)
    questionable: list[tuple[str, str]] = field(default_factory=list)  # (namn, status t.ex. "Ques", "Doubt")
    starter_status: dict[str, str] = field(default_factory=dict)  # normaliserat namn -> skadestatus i startfemman


_PLAYER_RE = re.compile(
    r'<li class="lineup__player[^"]*"[^>]*>(.*?)</li>',
    re.S,
)
_NAME_RE = re.compile(r'<a [^>]*title="([^"]+)"')
_INJ_RE = re.compile(r'<span class="lineup__inj">([^<]*)</span>')


def _parse_players(chunk: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for m in _PLAYER_RE.finditer(chunk):
        body = m.group(1)
        nm = _NAME_RE.search(body)
        if not nm:
            continue
        inj = _INJ_RE.search(body)
        out.append((_html.unescape(nm.group(1)).strip(), (inj.group(1).strip() if inj else "")))
    return out


def parse_rotowire_lineups(page: str) -> dict[str, TeamLineup]:
    """Returnerar {lagförkortning: TeamLineup} för alla matcher på sidan."""
    result: dict[str, TeamLineup] = {}
    parts = page.split('<div class="lineup__box">')[1:]
    for box in parts:
        abbrs = re.findall(r'class="lineup__abbr">([A-Z]{2,4})<', box)
        if len(abbrs) < 2:
            continue
        visit_abbr, home_abbr = (_ABBR_FIX.get(a, a) for a in abbrs[:2])
        for side, abbr in (("is-visit", visit_abbr), ("is-home", home_abbr)):
            m = re.search(r'<ul class="lineup__list ' + side + r'">(.*?)</ul>', box, re.S)
            if not m:
                continue
            block = m.group(1)
            confirmed = "is-confirmed" in block.split("lineup__player")[0]
            head, _, tail = block.partition("MAY NOT PLAY")
            lu = TeamLineup(team=abbr, confirmed=confirmed)
            for name, inj in _parse_players(head):
                lu.starters.append(name)
                if inj:
                    lu.starter_status[normalize_player_name(name)] = inj
            for name, inj in _parse_players(tail):
                low = inj.lower()
                if low.startswith("out"):
                    lu.out.append(name)
                elif low:
                    lu.questionable.append((name, inj))
            result[abbr] = lu
    return result


def fetch_rotowire_lineups(timeout: int = 15) -> dict[str, TeamLineup]:
    resp = requests.get(
        ROTOWIRE_LINEUPS_URL,
        headers={"User-Agent": "Mozilla/5.0 (compatible; personal-nba-model)"},
        timeout=timeout,
    )
    resp.raise_for_status()
    return parse_rotowire_lineups(resp.text)


_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}


def name_key(name: str) -> str:
    """Namnnyckel utan accenter, punkter och suffix (Jr., III) så Rotowire-namn matchar spelloggarnas namn."""
    base = normalize_player_name(name).replace(".", "").replace("'", "").replace("-", " ")
    toks = [t for t in base.split() if t not in _SUFFIXES]
    return " ".join(toks)


def canonicalize_lineups(lineups: dict[str, TeamLineup], known_names) -> dict[str, TeamLineup]:
    """Byter Rotowire-namn mot motsvarande namn i spelloggarna (om de går att para ihop entydigt)."""
    by_key: dict[str, str | None] = {}
    for n in known_names:
        k = name_key(str(n))
        by_key[k] = str(n) if k not in by_key else None  # None = tvetydigt

    def fix(n: str) -> str:
        return by_key.get(name_key(n)) or n

    out: dict[str, TeamLineup] = {}
    for team, lu in lineups.items():
        starters = [fix(n) for n in lu.starters]
        out[team] = TeamLineup(
            team=lu.team,
            confirmed=lu.confirmed,
            starters=starters,
            out=[fix(n) for n in lu.out],
            questionable=[(fix(n), st) for n, st in lu.questionable],
            starter_status={
                normalize_player_name(fix(orig)): st
                for orig in lu.starters
                for key, st in lu.starter_status.items()
                if normalize_player_name(orig) == key
            },
        )
    return out
