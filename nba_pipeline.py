#!/usr/bin/env python3
"""
NBA data + prediction pipeline (single file, SQLite storage).

What it does
  backfill   Box scores (team + player) for every season since NBA_FIRST_SEASON (default 2020-21)
  update     Daily refresh: schedule, new box scores + starters, official injury report,
             official/projected lineups, player-prop lines (if ODDS_API_KEY is set)
  predict    Team score / spread / total / win-prob and player-prop projections for upcoming games
  daily      update + predict + HTML report (this is the one to schedule)
  props-backfill  Historical player-prop lines since 2023-05 (The Odds API, paid credits)
  backtest   Walk-forward accuracy check of the team model and (if lines exist) the prop model
  selftest   Offline end-to-end test on a synthetic league (no network needed)

Data sources
  Schedule / live box scores / official lineups : cdn.nba.com  (static JSON)
  Historical box scores (backfill)              : stats.nba.com leaguegamelog
  Injury reports                                : official.nba.com PDFs (ak-static.cms.nba.com)
  Player props                                  : The Odds API (the NBA does NOT publish prop lines)
"""
from __future__ import annotations

import argparse
import datetime as dt
import logging
import math
import os
import re
import sqlite3
import sys
import time
import unicodedata
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

log = logging.getLogger("nba")

DB_PATH = os.environ.get("NBA_DB", "nba.db")
OUT_DIR = Path(os.environ.get("NBA_OUT", "output"))
FIRST_SEASON = int(os.environ.get("NBA_FIRST_SEASON", "2020"))  # 2020 -> 2020-21 season (ends in 2021)
ODDS_KEY = os.environ.get("ODDS_API_KEY", "")
ET = ZoneInfo("America/New_York")

# --------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------
TEAMS = {
    "ATL": "Atlanta Hawks", "BOS": "Boston Celtics", "BKN": "Brooklyn Nets", "CHA": "Charlotte Hornets",
    "CHI": "Chicago Bulls", "CLE": "Cleveland Cavaliers", "DAL": "Dallas Mavericks", "DEN": "Denver Nuggets",
    "DET": "Detroit Pistons", "GSW": "Golden State Warriors", "HOU": "Houston Rockets", "IND": "Indiana Pacers",
    "LAC": "LA Clippers", "LAL": "Los Angeles Lakers", "MEM": "Memphis Grizzlies", "MIA": "Miami Heat",
    "MIL": "Milwaukee Bucks", "MIN": "Minnesota Timberwolves", "NOP": "New Orleans Pelicans",
    "NYK": "New York Knicks", "OKC": "Oklahoma City Thunder", "ORL": "Orlando Magic",
    "PHI": "Philadelphia 76ers", "PHX": "Phoenix Suns", "POR": "Portland Trail Blazers",
    "SAC": "Sacramento Kings", "SAS": "San Antonio Spurs", "TOR": "Toronto Raptors",
    "UTA": "Utah Jazz", "WAS": "Washington Wizards",
}
TEAM_BY_NAME = {v: k for k, v in TEAMS.items()}
TEAM_BY_NAME["Los Angeles Clippers"] = "LAC"
TEAM_NAMES_LONGEST_FIRST = sorted(TEAM_BY_NAME, key=len, reverse=True)

STATS_URL = "https://stats.nba.com/stats/"
CDN_SCHEDULE = "https://cdn.nba.com/static/json/staticData/scheduleLeagueV2.json"
CDN_BOX = "https://cdn.nba.com/static/json/liveData/boxscore/boxscore_{gid}.json"
INJ_BASE = "https://ak-static.cms.nba.com/referee/injury/"
ODDS_BASE = "https://api.the-odds-api.com/v4"

STATS_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/124.0 Safari/537.36",
    "Referer": "https://www.nba.com/", "Origin": "https://www.nba.com",
    "Accept": "application/json, text/plain, */*", "Accept-Language": "en-US,en;q=0.9",
    "x-nba-stats-origin": "stats", "x-nba-stats-token": "true",
}
CDN_HEADERS = {"User-Agent": STATS_HEADERS["User-Agent"], "Referer": "https://www.nba.com/",
               "Accept": "application/json"}

SEASON_TYPES = ["Regular Season", "PlayIn", "Playoffs", "IST"]  # IST = NBA Cup knockout games (best effort)
GAMEID_TYPE = {"002": "Regular Season", "004": "Playoffs", "005": "PlayIn", "006": "IST"}

MARKET_MAP = {  # Odds API market -> our stat name
    "player_points": "points", "player_rebounds": "rebounds", "player_assists": "assists",
    "player_threes": "threes", "player_points_rebounds_assists": "pra",
    "player_steals": "steals", "player_blocks": "blocks",
}
DEFAULT_MARKETS = ["player_points", "player_rebounds", "player_assists", "player_threes",
                   "player_points_rebounds_assists"]
STAT_COL = {"points": "pts", "rebounds": "reb", "assists": "ast", "threes": "fg3m",
            "pra": "pra", "steals": "stl", "blocks": "blk"}

PROB_OUT = {"Out": 1.0, "Doubtful": 0.85, "Questionable": 0.35, "Probable": 0.10, "Available": 0.0}
INJ_PTS_FACTOR = 0.30   # team pts lost per ppg of an absent player (rest is redistributed)
EWM_HL_TEAM = 10        # games
EWM_HL_PLAYER = 8       # games

SESSION = requests.Session()

SCHEMA = """
CREATE TABLE IF NOT EXISTS games(
  game_id TEXT PRIMARY KEY, season INT, season_type TEXT, game_date TEXT, tip_utc TEXT, status INT,
  home_tri TEXT, away_tri TEXT, home_pts INT, away_pts INT);
CREATE TABLE IF NOT EXISTS team_box(
  game_id TEXT, team_tri TEXT, opp_tri TEXT, is_home INT, game_date TEXT, season INT,
  minutes REAL, pts INT, fgm INT, fga INT, fg3m INT, fg3a INT, ftm INT, fta INT, oreb INT, dreb INT,
  reb INT, ast INT, stl INT, blk INT, tov INT, pf INT, plus_minus REAL,
  PRIMARY KEY(game_id, team_tri));
CREATE TABLE IF NOT EXISTS player_box(
  game_id TEXT, player_id INT, player_name TEXT, name_key TEXT, team_tri TEXT, opp_tri TEXT, is_home INT,
  game_date TEXT, season INT, minutes REAL, pts INT, reb INT, ast INT, stl INT, blk INT, tov INT,
  fgm INT, fga INT, fg3m INT, fg3a INT, ftm INT, fta INT, starter INT,
  PRIMARY KEY(game_id, player_id));
CREATE INDEX IF NOT EXISTS ix_pb_date ON player_box(game_date);
CREATE INDEX IF NOT EXISTS ix_pb_key ON player_box(name_key);
CREATE TABLE IF NOT EXISTS injuries(
  report_ts TEXT, game_date TEXT, game_time TEXT, matchup TEXT, team_tri TEXT, player_name TEXT,
  name_key TEXT, status TEXT, reason TEXT, PRIMARY KEY(report_ts, team_tri, name_key));
CREATE TABLE IF NOT EXISTS lineups(
  game_id TEXT, team_tri TEXT, name_key TEXT, player_name TEXT, is_starter INT, source TEXT, asof_ts TEXT,
  PRIMARY KEY(game_id, team_tri, name_key, source));
CREATE TABLE IF NOT EXISTS props(
  snapshot_ts TEXT, game_date TEXT, home_tri TEXT, away_tri TEXT, event_id TEXT, player_name TEXT,
  name_key TEXT, market TEXT, bookmaker TEXT, line REAL, over_price REAL, under_price REAL,
  PRIMARY KEY(snapshot_ts, event_id, name_key, market, bookmaker, line));
CREATE INDEX IF NOT EXISTS ix_props_date ON props(game_date);
CREATE TABLE IF NOT EXISTS pred_games(
  run_date TEXT, game_id TEXT, game_date TEXT, home_tri TEXT, away_tri TEXT, home_pts REAL, away_pts REAL,
  spread REAL, total REAL, home_win_prob REAL, exp_pace REAL, PRIMARY KEY(run_date, game_id));
CREATE TABLE IF NOT EXISTS pred_props(
  run_date TEXT, game_date TEXT, team_tri TEXT, opp_tri TEXT, player_name TEXT, name_key TEXT, market TEXT,
  proj REAL, sd REAL, proj_minutes REAL, p_play REAL, line REAL, model_p_over REAL, novig_p_over REAL,
  edge REAL, pick TEXT, best_price REAL, ev REAL, PRIMARY KEY(run_date, game_date, name_key, market));
"""


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def et_now() -> dt.datetime:
    return dt.datetime.now(ET)


def season_str(y: int) -> str:
    return f"{y}-{str(y + 1)[-2:]}"


def current_season_start(d: dt.date) -> int:
    return d.year if d.month >= 9 else d.year - 1


SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}


def name_key(name: str) -> str:
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    s = re.sub(r"[^a-zA-Z0-9 ]", " ", s).lower()
    return " ".join(t for t in s.split() if t not in SUFFIXES)


def connect(path: str = DB_PATH) -> sqlite3.Connection:
    con = sqlite3.connect(path)
    con.execute("PRAGMA journal_mode=WAL")
    con.executescript(SCHEMA)
    return con


def upsert(con, table, df, pk, keep_if_null=(), skip_update=()):
    """INSERT ... ON CONFLICT DO UPDATE for a DataFrame."""
    if df is None or len(df) == 0:
        return 0
    cols = list(df.columns)
    sets = []
    for c in cols:
        if c in pk or c in skip_update:
            continue
        sets.append(f"{c}=COALESCE(excluded.{c},{table}.{c})" if c in keep_if_null else f"{c}=excluded.{c}")
    action = f"UPDATE SET {','.join(sets)}" if sets else "NOTHING"
    sql = (f"INSERT INTO {table} ({','.join(cols)}) VALUES ({','.join(['?'] * len(cols))}) "
           f"ON CONFLICT({','.join(pk)}) DO {action}")
    clean = df.astype(object).where(df.notna(), None)
    con.executemany(sql, clean.values.tolist())
    con.commit()
    return len(df)


def get_json(url, params=None, headers=None, retries=4, timeout=30, allow_404=False):
    last = None
    for i in range(retries):
        try:
            r = SESSION.get(url, params=params, headers=headers, timeout=timeout)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 404 and allow_404:
                return None
            last = f"HTTP {r.status_code}"
            if r.status_code in (401, 403, 404):
                break
        except (requests.RequestException, ValueError) as e:
            last = str(e)
        time.sleep(2 ** i)
    raise RuntimeError(f"GET {url} failed: {last}")


def american_to_prob(p):
    p = float(p)
    return 100 / (p + 100) if p > 0 else -p / (-p + 100)


def american_to_dec(p):
    p = float(p)
    return 1 + p / 100 if p > 0 else 1 + 100 / -p


def norm_cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def wavg(x, hl):
    """Exponentially weighted mean/sd of an oldest->newest array (weight halves every `hl` items)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    w = 0.5 ** ((n - 1 - np.arange(n)) / hl)
    w /= w.sum()
    mu = float((w * x).sum())
    var = float((w * (x - mu) ** 2).sum()) * n / max(n - 1, 1)
    return mu, math.sqrt(var)


# --------------------------------------------------------------------------------------
# Ingest: stats.nba.com (historical backfill) -----------------------------------------
# --------------------------------------------------------------------------------------
def fetch_gamelog(season: str, season_type: str, ptype: str, date_from: str | None = None) -> pd.DataFrame:
    params = dict(Counter=0, DateFrom=date_from or "", DateTo="", Direction="DESC", LeagueID="00",
                  PlayerOrTeam=ptype, Season=season, SeasonType=season_type, Sorter="DATE")
    j = get_json(STATS_URL + "leaguegamelog", params, STATS_HEADERS, timeout=60)
    rs = j["resultSets"][0]
    time.sleep(0.8)
    return pd.DataFrame(rs["rowSet"], columns=rs["headers"])


def _common_cols(df, season_year):
    out = pd.DataFrame({
        "game_id": df["GAME_ID"].astype(str),
        "game_date": pd.to_datetime(df["GAME_DATE"]).dt.strftime("%Y-%m-%d"),
        "team_tri": df["TEAM_ABBREVIATION"],
        "is_home": df["MATCHUP"].str.contains("vs.", regex=False).astype(int),
        "opp_tri": df["MATCHUP"].str[-3:],
        "season": season_year,
    })
    return out


def ingest_season(con, year: int, date_from: str | None = None):
    season = season_str(year)
    n_t = n_p = 0
    for st in SEASON_TYPES:
        try:
            t = fetch_gamelog(season, st, "T", date_from)
            p = fetch_gamelog(season, st, "P", date_from)
        except Exception as e:  # noqa: BLE001
            level = log.warning if st in ("Regular Season",) else log.info
            level("  %s %s skipped: %s", season, st, e)
            continue
        if t.empty:
            continue
        tb = _common_cols(t, year)
        tb["minutes"] = t["MIN"]
        for c_db, c_api in [("pts", "PTS"), ("fgm", "FGM"), ("fga", "FGA"), ("fg3m", "FG3M"), ("fg3a", "FG3A"),
                            ("ftm", "FTM"), ("fta", "FTA"), ("oreb", "OREB"), ("dreb", "DREB"), ("reb", "REB"),
                            ("ast", "AST"), ("stl", "STL"), ("blk", "BLK"), ("tov", "TOV"), ("pf", "PF"),
                            ("plus_minus", "PLUS_MINUS")]:
            tb[c_db] = t[c_api]
        n_t += upsert(con, "team_box", tb, ["game_id", "team_tri"])
        # games: one row per game from home/away rows
        h = tb[tb.is_home == 1].set_index("game_id")
        a = tb[tb.is_home == 0].set_index("game_id")
        g = pd.DataFrame({"season": year, "season_type": st, "game_date": h.game_date, "status": 3,
                          "home_tri": h.team_tri, "away_tri": a.team_tri.reindex(h.index),
                          "home_pts": h.pts, "away_pts": a.pts.reindex(h.index)}).reset_index()
        g["tip_utc"] = None
        g = g[["game_id", "season", "season_type", "game_date", "tip_utc", "status",
               "home_tri", "away_tri", "home_pts", "away_pts"]]
        upsert(con, "games", g, ["game_id"], keep_if_null=["tip_utc"])
        if not p.empty:
            pb = _common_cols(p, year)
            pb["player_id"] = p["PLAYER_ID"]
            pb["player_name"] = p["PLAYER_NAME"]
            pb["name_key"] = p["PLAYER_NAME"].map(name_key)
            pb["minutes"] = pd.to_numeric(p["MIN"], errors="coerce")
            for c_db, c_api in [("pts", "PTS"), ("reb", "REB"), ("ast", "AST"), ("stl", "STL"), ("blk", "BLK"),
                                ("tov", "TOV"), ("fgm", "FGM"), ("fga", "FGA"), ("fg3m", "FG3M"),
                                ("fg3a", "FG3A"), ("ftm", "FTM"), ("fta", "FTA")]:
                pb[c_db] = p[c_api]
            pb["starter"] = None
            pb = pb[pb.minutes.fillna(0) > 0]
            n_p += upsert(con, "player_box", pb, ["game_id", "player_id"], skip_update=["starter"])
    log.info("  %s: %d team rows, %d player rows", season, n_t, n_p)


def cdn_game_ids(year: int):
    yy = f"{year % 100:02d}"
    for n in range(1, 1231):
        yield f"002{yy}{n:05d}"
    for n in range(1, 7):
        yield f"005{yy}{n:05d}"
    for r in range(1, 5):
        for s in range(0, 8):
            for g in range(1, 8):
                yield f"004{yy}00{r}{s}{g}"


def _fetch_cdn(gid):
    try:
        return gid, get_json(CDN_BOX.format(gid=gid), headers=CDN_HEADERS, allow_404=True, retries=2, timeout=20)
    except Exception:  # noqa: BLE001
        return gid, None


def ingest_season_cdn(con, year: int, workers=8):
    """Backfill one season by walking game ids on cdn.nba.com (works from cloud IPs)."""
    from concurrent.futures import ThreadPoolExecutor
    have = {r[0] for r in con.execute("SELECT DISTINCT game_id FROM team_box WHERE season=?", (year,))}
    todo = [g for g in cdn_game_ids(year) if g not in have]
    log.info("  %s: probing %d game ids on cdn.nba.com", season_str(year), len(todo))
    n = 0
    with ThreadPoolExecutor(workers) as ex:
        for i in range(0, len(todo), 200):
            for gid, j in ex.map(_fetch_cdn, todo[i:i + 200]):
                if not j or "game" not in j:
                    continue
                g = j["game"]
                if g.get("gameStatus") != 3:
                    continue
                gdate = (g.get("gameEt") or g.get("gameTimeLTZ") or g.get("gameTimeUTC"))[:10]
                _, tb, pb, _ = parse_cdn_box(j, gdate, year)
                upsert(con, "team_box", tb, ["game_id", "team_tri"])
                upsert(con, "player_box", pb, ["game_id", "player_id"])
                gm = pd.DataFrame([dict(game_id=g["gameId"], season=year, season_type=GAMEID_TYPE.get(gid[:3], "Regular Season"),
                                        game_date=gdate, tip_utc=g.get("gameTimeUTC"), status=3,
                                        home_tri=g["homeTeam"]["teamTricode"], away_tri=g["awayTeam"]["teamTricode"],
                                        home_pts=g["homeTeam"].get("score"), away_pts=g["awayTeam"].get("score"))])
                upsert(con, "games", gm, ["game_id"], keep_if_null=["tip_utc"])
                n += 1
    log.info("  %s: %d new games loaded from cdn", season_str(year), n)


def stats_reachable() -> bool:
    try:
        get_json(STATS_URL + "leaguegamelog", dict(Counter=0, DateFrom="", DateTo="", Direction="DESC", LeagueID="00",
                 PlayerOrTeam="T", Season=season_str(FIRST_SEASON), SeasonType="Regular Season", Sorter="DATE"),
                 STATS_HEADERS, retries=1, timeout=20)
        return True
    except Exception:  # noqa: BLE001
        return False


def cmd_backfill(con, first_season=FIRST_SEASON, source="auto"):
    today = et_now().date()
    if source == "auto":
        source = "stats" if stats_reachable() else "espn"
        log.info("Backfill source: %s", source)
    for y in range(first_season, current_season_start(today) + 1):
        have = con.execute("SELECT COUNT(*) FROM team_box WHERE season=?", (y,)).fetchone()[0]
        if y < current_season_start(today) and have > 2200:
            log.info("Season %s already loaded (%d team rows) - skipping", season_str(y), have)
            continue
        log.info("Backfilling %s ...", season_str(y))
        {"stats": ingest_season, "cdn": ingest_season_cdn, "espn": ingest_season_espn}[source](con, y)


def ingest_recent(con, days_back=4):
    y = current_season_start(et_now().date())
    row = con.execute("SELECT MAX(game_date) FROM team_box WHERE season=?", (y,)).fetchone()[0]
    if row is None:
        log.info("No current-season data yet; loading whole season")
        ingest_season(con, y)
        return
    d0 = dt.date.fromisoformat(row) - dt.timedelta(days=days_back)
    ingest_season(con, y, date_from=d0.strftime("%m/%d/%Y"))


# --------------------------------------------------------------------------------------
# Ingest: cdn.nba.com (schedule, live box scores, official lineups) ----------------------
# --------------------------------------------------------------------------------------
def refresh_schedule_cdn(con):
    j = get_json(CDN_SCHEDULE, headers=CDN_HEADERS)
    rows = []
    for gd in j["leagueSchedule"]["gameDates"]:
        for g in gd["games"]:
            gid = g["gameId"]
            st = GAMEID_TYPE.get(gid[:3])
            if not st or not g["homeTeam"].get("teamTricode") or not g["awayTeam"].get("teamTricode"):
                continue  # preseason / all-star / TBD playoff slots
            final = g["gameStatus"] == 3
            rows.append(dict(
                game_id=gid, season=2000 + int(gid[3:5]), season_type=st,
                game_date=g["gameDateEst"][:10], tip_utc=g.get("gameDateTimeUTC"), status=g["gameStatus"],
                home_tri=g["homeTeam"]["teamTricode"], away_tri=g["awayTeam"]["teamTricode"],
                home_pts=g["homeTeam"].get("score") if final else None,
                away_pts=g["awayTeam"].get("score") if final else None))
    df = pd.DataFrame(rows)
    upsert(con, "games", df, ["game_id"], keep_if_null=["tip_utc", "home_pts", "away_pts"])
    log.info("Schedule: %d games upserted", len(df))


def parse_minutes(v) -> float:
    if v in (None, ""):
        return 0.0
    if isinstance(v, (int, float)):
        return float(v)
    m = re.match(r"PT(\d+)M([\d.]+)S", v)
    if m:
        return int(m[1]) + float(m[2]) / 60
    m = re.match(r"(\d+):(\d+)", v)
    return int(m[1]) + int(m[2]) / 60 if m else 0.0


def parse_cdn_box(j, game_date, season):
    g = j["game"]
    team_rows, player_rows, lineup_rows = [], [], []
    for side, other in (("homeTeam", "awayTeam"), ("awayTeam", "homeTeam")):
        t, o = g[side], g[other]
        tri, otri, is_home = t["teamTricode"], o["teamTricode"], int(side == "homeTeam")
        s = t.get("statistics") or {}
        team_rows.append(dict(
            game_id=g["gameId"], team_tri=tri, opp_tri=otri, is_home=is_home, game_date=game_date, season=season,
            minutes=parse_minutes(s.get("minutes")), pts=s.get("points", t.get("score")),
            fgm=s.get("fieldGoalsMade"), fga=s.get("fieldGoalsAttempted"), fg3m=s.get("threePointersMade"),
            fg3a=s.get("threePointersAttempted"), ftm=s.get("freeThrowsMade"), fta=s.get("freeThrowsAttempted"),
            oreb=s.get("reboundsOffensive"), dreb=s.get("reboundsDefensive"), reb=s.get("reboundsTotal"),
            ast=s.get("assists"), stl=s.get("steals"), blk=s.get("blocks"),
            tov=s.get("turnoversTotal", s.get("turnovers")), pf=s.get("foulsPersonal"), plus_minus=None))
        for p in t.get("players", []):
            ps = p.get("statistics") or {}
            mins = parse_minutes(ps.get("minutes"))
            starter = 1 if str(p.get("starter", "0")) == "1" else 0
            nm = p.get("name") or f"{p.get('firstName', '')} {p.get('familyName', '')}".strip()
            if starter:
                lineup_rows.append(dict(game_id=g["gameId"], team_tri=tri, name_key=name_key(nm),
                                        player_name=nm, is_starter=1))
            if mins > 0:
                player_rows.append(dict(
                    game_id=g["gameId"], player_id=p["personId"], player_name=nm, name_key=name_key(nm),
                    team_tri=tri, opp_tri=otri, is_home=is_home, game_date=game_date, season=season, minutes=mins,
                    pts=ps.get("points"), reb=ps.get("reboundsTotal"), ast=ps.get("assists"),
                    stl=ps.get("steals"), blk=ps.get("blocks"), tov=ps.get("turnovers"),
                    fgm=ps.get("fieldGoalsMade"), fga=ps.get("fieldGoalsAttempted"),
                    fg3m=ps.get("threePointersMade"), fg3a=ps.get("threePointersAttempted"),
                    ftm=ps.get("freeThrowsMade"), fta=ps.get("freeThrowsAttempted"), starter=starter))
    return g.get("gameStatus"), pd.DataFrame(team_rows), pd.DataFrame(player_rows), pd.DataFrame(lineup_rows)


def fetch_missing_boxes(con, starter_days=14, limit=400):
    """Final games with no box score, plus recent finals that are missing starter flags."""
    cutoff = (et_now().date() - dt.timedelta(days=starter_days)).isoformat()
    q = f"""
      SELECT g.game_id, g.game_date, g.season, g.home_tri, g.away_tri, g.home_pts, g.away_pts FROM games g
      WHERE g.status=3 AND g.game_date >= '{FIRST_SEASON}-09-01' AND (
        NOT EXISTS (SELECT 1 FROM team_box t WHERE t.game_id=g.game_id)
        OR (g.game_date >= '{cutoff}' AND g.game_id IN (
             SELECT game_id FROM player_box GROUP BY game_id HAVING SUM(COALESCE(starter,0))=0)))
      ORDER BY g.game_date DESC LIMIT {int(limit)}"""
    todo = con.execute(q).fetchall()
    ok = 0
    for gid, gdate, season, h, a, hp, ap in todo:
        meta = dict(game_id=gid, game_date=gdate, season=season, home_tri=h, away_tri=a, home_pts=hp, away_pts=ap)
        try:
            if len(gid) == 10 and gid.startswith("00"):      # NBA game id -> cdn.nba.com
                j = get_json(CDN_BOX.format(gid=gid), headers=CDN_HEADERS, allow_404=True, retries=2)
                if not j:
                    continue
                status, tb, pb, _ = parse_cdn_box(j, gdate, season)
                if status != 3:
                    continue
            else:                                              # ESPN event id
                j = _espn_json("/summary", {"event": gid})
                tb, pb = parse_espn_summary(j, meta) if j else (None, None)
                if tb is None:
                    continue
        except Exception as e:  # noqa: BLE001
            log.warning("box %s: %s", gid, e)
            continue
        upsert(con, "team_box", tb, ["game_id", "team_tri"])
        upsert(con, "player_box", pb, ["game_id", "player_id"])
        ok += 1
    log.info("Box scores fetched: %d of %d candidates", ok, len(todo))


# --------------------------------------------------------------------------------------
# ESPN public JSON feed (reachable from cloud servers; same games/box scores as the NBA) --
# --------------------------------------------------------------------------------------
ESPN = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
ESPN_HEADERS = {"User-Agent": STATS_HEADERS["User-Agent"], "Accept": "application/json"}
ESPN_TRI = {"GS": "GSW", "NY": "NYK", "NO": "NOP", "SA": "SAS", "UTAH": "UTA", "WSH": "WAS", "PHO": "PHX"}
ESPN_STYPE = {2: "Regular Season", 3: "Playoffs", 5: "PlayIn"}


def etri(a) -> str:
    a = (a or "").upper()
    return ESPN_TRI.get(a, a)


def _num(x) -> float:
    s = str(x if x is not None else "").strip()
    if ":" in s:
        a, b = s.split(":", 1)
        try:
            return float(a) + float(b) / 60
        except ValueError:
            return 0.0
    try:
        return float(s)
    except ValueError:
        return 0.0


def _ma(x):
    m = re.match(r"^\s*(\d+)\s*-\s*(\d+)\s*$", str(x or ""))
    return (int(m[1]), int(m[2])) if m else (0, 0)


def _espn_json(path, params=None):
    try:
        return get_json(ESPN + path, params, ESPN_HEADERS, retries=3, timeout=25, allow_404=True)
    except Exception:  # noqa: BLE001
        return None


def parse_espn_scoreboard(j) -> list[dict]:
    rows = []
    for ev in j.get("events", []):
        try:
            comp = ev["competitions"][0]
            st = ev["status"]["type"]
            stype = (ev.get("season") or {}).get("type")
            if stype not in ESPN_STYPE or st.get("name") in ("STATUS_POSTPONED", "STATUS_CANCELED"):
                continue
            cs = {c["homeAway"]: c for c in comp["competitors"]}
            home, away = etri(cs["home"]["team"]["abbreviation"]), etri(cs["away"]["team"]["abbreviation"])
            if home not in TEAMS or away not in TEAMS:
                continue  # all-star / exhibition
            d = dt.datetime.fromisoformat(ev["date"].replace("Z", "+00:00")).astimezone(ET)
            final = bool(st.get("completed"))
            rows.append(dict(
                game_id=str(ev["id"]), season=current_season_start(d.date()), season_type=ESPN_STYPE[stype],
                game_date=d.date().isoformat(), tip_utc=ev["date"],
                status=3 if final else (2 if st.get("state") == "in" else 1),
                home_tri=home, away_tri=away,
                home_pts=int(float(cs["home"].get("score") or 0)) if final else None,
                away_pts=int(float(cs["away"].get("score") or 0)) if final else None))
        except (KeyError, IndexError, ValueError, TypeError):
            continue
    return rows


def parse_espn_summary(j, meta: dict):
    """meta: a games-table row (game_id, game_date, season, home_tri, away_tri, home_pts, away_pts)."""
    tb, pb = [], []
    home, away = meta["home_tri"], meta["away_tri"]
    for blk in (j.get("boxscore") or {}).get("players", []):
        tri = etri((blk.get("team") or {}).get("abbreviation"))
        if tri not in (home, away):
            continue
        opp, is_home = (away if tri == home else home), int(tri == home)
        tot = dict.fromkeys(["pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                             "stl", "blk", "tov", "pf"], 0)
        n_players = 0
        for grp in blk.get("statistics", []):
            labels = grp.get("labels") or grp.get("names") or grp.get("keys") or []
            ix = {lab: i for i, lab in enumerate(labels)}

            def val(st, k, ix=ix):
                i = ix.get(k)
                return st[i] if i is not None and i < len(st) else None

            for a in grp.get("athletes", []):
                st, ath = a.get("stats") or [], a.get("athlete") or {}
                if not st or a.get("didNotPlay") or not ath.get("id"):
                    continue
                mins = _num(val(st, "MIN"))
                if mins <= 0:
                    continue
                fgm, fga = _ma(val(st, "FG"))
                f3m, f3a = _ma(val(st, "3PT"))
                ftm, fta = _ma(val(st, "FT"))
                r = dict(pts=int(_num(val(st, "PTS"))), reb=int(_num(val(st, "REB"))), ast=int(_num(val(st, "AST"))),
                         stl=int(_num(val(st, "STL"))), blk=int(_num(val(st, "BLK"))), tov=int(_num(val(st, "TO"))),
                         oreb=int(_num(val(st, "OREB"))), dreb=int(_num(val(st, "DREB"))),
                         pf=int(_num(val(st, "PF"))), fgm=fgm, fga=fga, fg3m=f3m, fg3a=f3a, ftm=ftm, fta=fta)
                for k in tot:
                    tot[k] += r.get(k, 0)
                nm = ath.get("displayName") or ath.get("shortName") or str(ath["id"])
                pb.append(dict(game_id=meta["game_id"], player_id=int(ath["id"]), player_name=nm, name_key=name_key(nm),
                               team_tri=tri, opp_tri=opp, is_home=is_home, game_date=meta["game_date"],
                               season=meta["season"], minutes=mins, pts=r["pts"], reb=r["reb"], ast=r["ast"],
                               stl=r["stl"], blk=r["blk"], tov=r["tov"], fgm=fgm, fga=fga, fg3m=f3m, fg3a=f3a,
                               ftm=ftm, fta=fta, starter=int(bool(a.get("starter")))))
                n_players += 1
        score = meta.get("home_pts") if is_home else meta.get("away_pts")
        tot["pts"] = int(score) if score is not None else tot["pts"]
        tb.append(dict(game_id=meta["game_id"], team_tri=tri, opp_tri=opp, is_home=is_home,
                       game_date=meta["game_date"], season=meta["season"], minutes=240.0, plus_minus=None, **tot))
    if len(tb) != 2 or len(pb) < 10 or min(t["fga"] for t in tb) == 0:
        return None, None
    return pd.DataFrame(tb), pd.DataFrame(pb)


def refresh_schedule(con, back=3, ahead=3):
    """Schedule + results from ESPN's public feed for a window around today (ET)."""
    from concurrent.futures import ThreadPoolExecutor
    today = et_now().date()
    days = [today + dt.timedelta(days=k) for k in range(-back, ahead + 1)]
    rows = []
    with ThreadPoolExecutor(6) as ex:
        for j in ex.map(lambda d: _espn_json("/scoreboard", {"dates": d.strftime("%Y%m%d"), "limit": 100}), days):
            if j:
                rows += parse_espn_scoreboard(j)
    if not rows:
        raise RuntimeError("ESPN scoreboard returned no games (blocked, or no games in this window)")
    upsert(con, "games", pd.DataFrame(rows), ["game_id"], keep_if_null=["tip_utc", "home_pts", "away_pts"])
    log.info("Schedule (ESPN): %d games upserted", len(rows))


def ingest_season_espn(con, year: int, workers=6):
    from concurrent.futures import ThreadPoolExecutor
    start = pd.Timestamp("2020-12-20") if year == 2020 else pd.Timestamp(f"{year}-10-01")
    end = min(pd.Timestamp(f"{year + 1}-07-01"), pd.Timestamp(et_now().date()) + pd.Timedelta(days=1))
    if start > end:
        return
    have = {r[0] for r in con.execute("SELECT DISTINCT game_id FROM team_box WHERE season=?", (year,))}
    days = list(pd.date_range(start, end))
    n_ok = n_bad = 0
    with ThreadPoolExecutor(workers) as ex:
        for i in range(0, len(days), 30):
            chunk = days[i:i + 30]
            rows = []
            for j in ex.map(lambda d: _espn_json("/scoreboard", {"dates": d.strftime("%Y%m%d"), "limit": 100}), chunk):
                if j:
                    rows += parse_espn_scoreboard(j)
            if not rows:
                continue
            upsert(con, "games", pd.DataFrame(rows), ["game_id"], keep_if_null=["tip_utc", "home_pts", "away_pts"])
            finals = [r for r in rows if r["status"] == 3 and r["game_id"] not in have]
            for meta, j in zip(finals, ex.map(lambda m: _espn_json("/summary", {"event": m["game_id"]}), finals)):
                tb, pb = parse_espn_summary(j, meta) if j else (None, None)
                if tb is None:
                    n_bad += 1
                    continue
                upsert(con, "team_box", tb, ["game_id", "team_tri"])
                upsert(con, "player_box", pb, ["game_id", "player_id"])
                n_ok += 1
            log.info("  %s: through %s  (%d games loaded, %d failed)", season_str(year), chunk[-1].date(), n_ok, n_bad)
    if n_bad and n_bad > n_ok * 0.1:
        log.warning("%s: %d games could not be parsed - ESPN's format may have changed", season_str(year), n_bad)


def cmd_diagnose():
    tests = [("ESPN scoreboard (schedule + box scores)", ESPN + "/scoreboard", ESPN_HEADERS),
             ("cdn.nba.com schedule", CDN_SCHEDULE, CDN_HEADERS),
             ("stats.nba.com", STATS_URL + "leaguegamelog?Counter=0&LeagueID=00&PlayerOrTeam=T&Season=2025-26"
              "&SeasonType=Regular%20Season&Sorter=DATE&Direction=DESC&DateFrom=&DateTo=", STATS_HEADERS),
             ("NBA injury report host", INJ_BASE, CDN_HEADERS)]
    for label, url, hdr in tests:
        try:
            r = requests.get(url, headers=hdr, timeout=20)
            print(f"{label:45s} HTTP {r.status_code}")
        except requests.RequestException as e:
            print(f"{label:45s} FAILED: {type(e).__name__}")

# --------------------------------------------------------------------------------------
# Injury report (official PDF) -----------------------------------------------------------
# --------------------------------------------------------------------------------------
STATUS_RE = r"(?:Out|Doubtful|Questionable|Probable|Available)"
ROW_RE = re.compile(rf"^(?P<name>[^,;/]+,\s*[^;/]+?)\s+(?P<status>{STATUS_RE})\b\s*(?P<reason>.*)$")


def parse_injury_text(text: str, report_ts: str) -> pd.DataFrame:
    """Parse the text of an official NBA injury-report PDF into rows. Blank cells carry forward."""
    cur_date = cur_time = cur_match = cur_team = None
    rows: list[dict] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("Injury Report:") or re.match(r"^Page \d+ of \d+", line) \
                or line.startswith("Game Date") or line.startswith("GameDate"):
            continue
        m = re.match(r"^(\d{2}/\d{2}/\d{4})\s+", line)
        if m:
            cur_date = dt.datetime.strptime(m[1], "%m/%d/%Y").date().isoformat()
            line = line[m.end():]
        m = re.match(r"^(\d{1,2}:\d{2}) \(ET\)\s*", line)
        if m:
            cur_time = m[1]
            line = line[m.end():]
        m = re.match(r"^([A-Z]{2,3}@[A-Z]{2,3})\s+", line)
        if m:
            cur_match = m[1]
            line = line[m.end():]
        for tn in TEAM_NAMES_LONGEST_FIRST:
            if line.startswith(tn):
                cur_team = TEAM_BY_NAME[tn]
                line = line[len(tn):].strip()
                break
        if not line or "NOT YET SUBMITTED" in line:
            continue
        m = ROW_RE.match(line)
        if m and cur_team:
            last, first = [s.strip() for s in m["name"].split(",", 1)]
            full = f"{first} {last}"
            rows.append(dict(report_ts=report_ts, game_date=cur_date, game_time=cur_time, matchup=cur_match,
                             team_tri=cur_team, player_name=full, name_key=name_key(full),
                             status=m["status"], reason=m["reason"].strip()))
        elif rows and cur_team:  # wrapped reason text
            rows[-1]["reason"] = (rows[-1]["reason"] + " " + line).strip()
    return pd.DataFrame(rows)



STATUS_SET = {"Out", "Doubtful", "Questionable", "Probable", "Available"}


def _team_from_text(t: str):
    t = " ".join((t or "").split())
    if not t:
        return None
    if t in TEAM_BY_NAME:
        return TEAM_BY_NAME[t]
    tris = {TEAM_BY_NAME[n] for n in TEAM_BY_NAME if n.startswith(t)}
    return tris.pop() if len(tris) == 1 else None


def parse_injury_words(pages: list[list[dict]], report_ts: str) -> pd.DataFrame:
    """Column-position parser. pages = per page list of {'text','x0','top'} words (pdfplumber extract_words).
    Column boundaries come from the header row, so it does not depend on how text lines are merged."""
    rows: list[dict] = []
    bounds = None
    carry = dict(date=None, time=None, match=None, team_txt="")
    for words in pages:
        lines: list[list] = []
        for w in sorted(words, key=lambda w: (w["top"], w["x0"])):
            if lines and abs(w["top"] - lines[-1][0]) <= 3:
                lines[-1][1].append(w)
            else:
                lines.append([w["top"], [w]])
        for _, lw in lines:
            lw.sort(key=lambda w: w["x0"])
            texts = [w["text"] for w in lw]
            joined = " ".join(texts)
            if "Matchup" in texts and "Reason" in texts and "Team" in texts:
                pos = {t: next(w["x0"] for w in lw if w["text"] == t) for t in ("Matchup", "Team", "Reason")}
                pl = [w["x0"] for w in lw if w["text"] == "Player"]
                cu = [w["x0"] for w in lw if w["text"] == "Current"]
                if pl and cu:
                    bounds = [pos["Matchup"], pos["Team"], pl[0], cu[0], pos["Reason"]]
                continue
            if bounds is None or joined.startswith("Injury Report") or re.match(r"^Page \d+ of \d+", joined):
                continue
            cells = [[] for _ in range(6)]  # prefix(date/time), matchup, team, player, status, reason
            for w in lw:
                k = sum(w["x0"] >= b - 3 for b in bounds)
                cells[k].append(w["text"])
            pre, match, team, player, status, reason = (" ".join(c).strip() for c in cells)
            m = re.search(r"\d{2}/\d{2}/\d{4}", pre)
            if m:
                carry["date"] = dt.datetime.strptime(m[0], "%m/%d/%Y").date().isoformat()
            m = re.search(r"\d{1,2}:\d{2}", pre)
            if m:
                carry["time"] = m[0]
            if match:
                carry["match"] = match.replace(" ", "")
            if "NOT YET SUBMITTED" in joined.upper():
                carry["team_txt"] = re.sub(r"(?i)not yet submitted", "", team or joined).strip()
                continue
            if team:
                if player or status:
                    carry["team_txt"] = team            # a new team block starts on this line
                elif not reason:
                    carry["team_txt"] += " " + team     # wrapped team name
            if player and status in STATUS_SET and "," in player:
                last, first = [x.strip() for x in player.split(",", 1)]
                tri = _team_from_text(carry["team_txt"])
                if tri:
                    full = f"{first} {last}"
                    rows.append(dict(report_ts=report_ts, game_date=carry["date"], game_time=carry["time"],
                                     matchup=carry["match"], team_tri=tri, player_name=full, name_key=name_key(full),
                                     status=status, reason=reason))
            elif not player and rows and (reason or status):
                rows[-1]["reason"] = (rows[-1]["reason"] + " " + status + " " + reason).strip()
    return pd.DataFrame(rows)


def injury_candidate_urls(now_et: dt.datetime, hours_back=30):
    """Newest-first candidate PDF URLs. 2026 files use _HH_MMPM; older half-hour files used _HHPM."""
    t = now_et.replace(second=0, microsecond=0, minute=(now_et.minute // 15) * 15)
    for k in range(hours_back * 4):
        s = t - dt.timedelta(minutes=15 * k)
        d, hh, mm, ap = s.strftime("%Y-%m-%d"), s.strftime("%I"), s.strftime("%M"), s.strftime("%p")
        yield s, f"{INJ_BASE}Injury-Report_{d}_{hh}_{mm}{ap}.pdf"
        if mm == "30":
            yield s, f"{INJ_BASE}Injury-Report_{d}_{hh}{ap}.pdf"


def fetch_injuries(con, max_reports=1):
    import io
    try:
        import pdfplumber
    except ImportError:
        log.warning("pdfplumber not installed - skipping injury report (pip install pdfplumber)")
        return
    found = 0
    for ts, url in injury_candidate_urls(et_now()):
        try:
            r = SESSION.get(url, headers=CDN_HEADERS, timeout=15)
        except requests.RequestException:
            continue
        if r.status_code != 200 or not r.content.startswith(b"%PDF"):
            continue
        with pdfplumber.open(io.BytesIO(r.content)) as pdf:
            text = "\n".join((pg.extract_text() or "") for pg in pdf.pages)
            pages = [[dict(text=w["text"], x0=w["x0"], top=w["top"])
                      for w in pg.extract_words(x_tolerance=2, y_tolerance=2)] for pg in pdf.pages]
        report_ts = ts.strftime("%Y-%m-%d %H:%M")
        df = parse_injury_words(pages, report_ts)
        if df.empty:
            df = parse_injury_text(text, report_ts)
        if df.empty:
            log.warning("Injury report parsed 0 rows. First lines of the PDF text (send these to the developer):\n%s",
                        "\n".join(text.splitlines()[:45]))
        upsert(con, "injuries", df, ["report_ts", "team_tri", "name_key"])
        log.info("Injury report %s: %d player rows (%s)", report_ts, len(df), url.rsplit("/", 1)[-1])
        found += 1
        if found >= max_reports:
            return
    if not found:
        log.warning("No injury report PDF found in the last 30h")


def injury_status_map(con, now_et=None, window_hours=36) -> dict:
    """{team_tri: {name_key: status}} using each player's most recent row within the window."""
    now_et = now_et or et_now()
    since = (now_et - dt.timedelta(hours=window_hours)).strftime("%Y-%m-%d %H:%M")
    df = pd.read_sql("SELECT team_tri,name_key,status,report_ts FROM injuries WHERE report_ts>=? "
                     "ORDER BY report_ts", con, params=(since,))
    out: dict = {}
    for r in df.itertuples():
        out.setdefault(r.team_tri, {})[r.name_key] = r.status
    return out


# --------------------------------------------------------------------------------------
# Player-prop lines (The Odds API) --------------------------------------------------------
# --------------------------------------------------------------------------------------
def odds_get(path, params):
    r = SESSION.get(ODDS_BASE + path, params=dict(params, apiKey=ODDS_KEY), timeout=45)
    if r.status_code != 200:
        raise RuntimeError(f"Odds API {path}: HTTP {r.status_code} {r.text[:200]}")
    return r.json(), r.headers.get("x-requests-remaining")


def parse_event_odds(ev, snapshot_ts) -> list[dict]:
    home, away = TEAM_BY_NAME.get(ev["home_team"]), TEAM_BY_NAME.get(ev["away_team"])
    ct = dt.datetime.fromisoformat(ev["commence_time"].replace("Z", "+00:00")).astimezone(ET)
    rows = []
    for bk in ev.get("bookmakers", []):
        for mk in bk.get("markets", []):
            market = MARKET_MAP.get(mk["key"])
            if not market:
                continue
            grouped: dict = {}
            for o in mk["outcomes"]:
                grouped.setdefault((o["description"], o.get("point")), {})[o["name"]] = o["price"]
            for (player, point), pr in grouped.items():
                rows.append(dict(snapshot_ts=snapshot_ts, game_date=ct.date().isoformat(), home_tri=home,
                                 away_tri=away, event_id=ev["id"], player_name=player, name_key=name_key(player),
                                 market=market, bookmaker=bk["key"], line=point,
                                 over_price=pr.get("Over"), under_price=pr.get("Under")))
    return rows


def fetch_props(con, markets=None, hours_ahead=None):
    """Current prop lines. Credit-saving rules: only after 3pm US Eastern (lines are best close to tip-off),
    only games starting within the next ODDS_HOURS_AHEAD hours (default 10), and never the same game twice
    within 10 hours. Set ODDS_FORCE=1 to ignore the time-of-day rule."""
    if not ODDS_KEY:
        log.info("ODDS_API_KEY not set - skipping player-prop lines")
        return
    if et_now().hour < 15 and os.environ.get("ODDS_FORCE") != "1":
        log.info("Prop lines are only collected after 3pm US Eastern (saves Odds API credits) - skipping")
        return
    markets = markets or DEFAULT_MARKETS
    hours_ahead = hours_ahead or float(os.environ.get("ODDS_HOURS_AHEAD", "10"))
    events, _ = odds_get("/sports/basketball_nba/events", {})
    now = dt.datetime.now(dt.timezone.utc)
    snap = now.strftime("%Y-%m-%d %H:%M")
    recent = {r[0] for r in con.execute("SELECT DISTINCT event_id FROM props WHERE snapshot_ts>=?",
                                        ((now - dt.timedelta(hours=10)).strftime("%Y-%m-%d %H:%M"),))}
    total = n_events = 0
    remaining = None
    for ev in events:
        ct = dt.datetime.fromisoformat(ev["commence_time"].replace("Z", "+00:00"))
        if not (now - dt.timedelta(hours=1) <= ct <= now + dt.timedelta(hours=hours_ahead)) or ev["id"] in recent:
            continue
        data, remaining = odds_get(f"/sports/basketball_nba/events/{ev['id']}/odds",
                                   {"regions": "us", "markets": ",".join(markets), "oddsFormat": "american"})
        total += upsert(con, "props", pd.DataFrame(parse_event_odds(data, snap)),
                        ["snapshot_ts", "event_id", "name_key", "market", "bookmaker", "line"])
        n_events += 1
    log.info("Prop lines stored: %d rows for %d games (Odds API credits left: %s)", total, n_events, remaining)


def cmd_props_backfill(con, start, end, markets, max_credits, reserve=500):
    """Historical prop snapshots (~60 min before tip). COST: 10 credits per market per game."""
    if not ODDS_KEY:
        sys.exit("Set ODDS_API_KEY first.")
    mk = [m for m in markets]
    per_event = 10 * len(mk)
    spent = 0
    done = {r[0] for r in con.execute("SELECT DISTINCT event_id FROM props")}
    days = pd.date_range(start, end).strftime("%Y-%m-%d")
    have_games = {r[0] for r in con.execute("SELECT DISTINCT game_date FROM games WHERE status=3")}
    for d in days:
        if d not in have_games:
            continue
        snap = f"{d}T16:00:00Z"
        try:
            evs, rem = odds_get("/historical/sports/basketball_nba/events", {"date": snap})
        except Exception as e:  # noqa: BLE001
            log.warning("%s events: %s", d, e)
            continue
        spent += 1
        for ev in evs.get("data", []):
            ct = dt.datetime.fromisoformat(ev["commence_time"].replace("Z", "+00:00"))
            if ct.astimezone(ET).date().isoformat() != d or ev["id"] in done:
                continue
            if spent + per_event > max_credits or (rem is not None and float(rem) < reserve):
                log.info("Credit budget reached (spent ~%d). Re-run later to resume.", spent)
                return
            at = (ct - dt.timedelta(minutes=60)).strftime("%Y-%m-%dT%H:%M:%SZ")
            try:
                data, rem = odds_get(f"/historical/sports/basketball_nba/events/{ev['id']}/odds",
                                     {"regions": "us", "markets": ",".join(mk), "oddsFormat": "american",
                                      "date": at})
            except Exception as e:  # noqa: BLE001
                log.warning("%s odds: %s", ev["id"], e)
                continue
            spent += per_event
            rows = parse_event_odds(data.get("data", {}), at)
            upsert(con, "props", pd.DataFrame(rows), ["snapshot_ts", "event_id", "name_key", "market", "bookmaker", "line"])
            done.add(ev["id"])
        log.info("%s done (credits left: %s)", d, rem)



HL_DAYS = float(os.environ.get("NBA_HL_DAYS", "45"))      # recency half-life in "play days"
LAM_RTG = float(os.environ.get("NBA_LAM_RTG", "12"))      # shrinkage of offence/defence ratings
LAM_PACE = float(os.environ.get("NBA_LAM_PACE", "3"))     # shrinkage of pace ratings
WINDOW_CLK = 330                                          # play-days of history used per fit


def fit_ratings(ti, oi, home, ortg, pace, w, n):
    """Weighted ridge: ortg = mu + h*home + O[team] + D[opp];  pace = p0 + P[team] + P[opp]."""
    m = len(ortg)
    rows = np.arange(m)
    X = np.zeros((m, 2 + 2 * n))
    X[:, 0], X[:, 1] = 1, home
    X[rows, 2 + ti] = 1
    X[rows, 2 + n + oi] = 1
    Xw = X * w[:, None]
    A = X.T @ Xw + np.diag(np.r_[0.0, 0.0, np.full(2 * n, LAM_RTG)])
    b = np.linalg.solve(A, Xw.T @ ortg)
    Z = np.zeros((m, 1 + n))
    Z[:, 0] = 1
    Z[rows, 1 + ti] += 1
    Z[rows, 1 + oi] += 1
    Zw = Z * w[:, None]
    bp = np.linalg.solve(Z.T @ Zw + np.diag(np.r_[0.0, np.full(n, LAM_PACE)]), Zw.T @ pace)
    return dict(mu=b[0], h=b[1], O=b[2:2 + n], D=b[2 + n:], p0=bp[0], P=bp[1:])


def rating_pts(r, t, o, home):
    ortg = r["mu"] + r["h"] * home + r["O"][t] + r["D"][o]
    return ortg * (r["p0"] + r["P"][t] + r["P"][o]) / 100.0


def _rating_arrays(df, tris):
    idx = {t: i for i, t in enumerate(tris)}
    days = pd.to_datetime(df.game_date).values.astype("datetime64[D]").astype(np.int64)
    u = np.unique(days)
    cu = np.cumsum(np.minimum(np.diff(u, prepend=u[0]), 5))       # off-season gap counts as 5 days
    return dict(idx=idx, ti=df.team_tri.map(idx).values, oi=df.opp_tri.map(idx).values,
                home=df.is_home.values.astype(float), ortg=df.ortg.values, pace=df.pace.values,
                days=days, u=u, cu=cu, clk=cu[np.searchsorted(u, days)])


def walk_forward_adjusted(df, tris):
    """Opponent-adjusted predicted points for every row, using only games played before that day."""
    a = _rating_arrays(df, tris)
    n = len(tris)
    base = np.full(len(df), np.nan)
    for k, d in enumerate(a["u"]):
        hi = np.searchsorted(a["days"], d, "left")
        lo = np.searchsorted(a["clk"], a["cu"][k] - WINDOW_CLK, "left")
        if hi - lo < 600:
            continue
        w = 0.5 ** ((a["cu"][k] - a["clk"][lo:hi]) / HL_DAYS)
        r = fit_ratings(a["ti"][lo:hi], a["oi"][lo:hi], a["home"][lo:hi], a["ortg"][lo:hi], a["pace"][lo:hi], w, n)
        sel = np.arange(hi, np.searchsorted(a["days"], d, "right"))
        base[sel] = rating_pts(r, a["ti"][sel], a["oi"][sel], a["home"][sel])
    return base


def rating_snapshot(df, tris):
    """Ratings as of 'tomorrow' (used for upcoming games)."""
    a = _rating_arrays(df, tris)
    now = a["clk"].max() + 1
    lo = np.searchsorted(a["clk"], now - WINDOW_CLK, "left")
    w = 0.5 ** ((now - a["clk"][lo:]) / HL_DAYS)
    r = fit_ratings(a["ti"][lo:], a["oi"][lo:], a["home"][lo:], a["ortg"][lo:], a["pace"][lo:], w, len(tris))
    r["idx"] = a["idx"]
    return r


def feats_from_base(base, home, b2b, o_b2b):
    base = np.asarray(base, dtype=float)
    one = np.ones_like(base)
    return np.column_stack([one, base, one * home, one * b2b, one * o_b2b])


# --------------------------------------------------------------------------------------
# Team model --------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------
def make_feats(ortg, o_drtg, pace, o_pace, lg_o, lg_p, home, b2b, o_b2b):
    ortg, o_drtg, pace, o_pace = map(lambda a: np.asarray(a, dtype=float), (ortg, o_drtg, pace, o_pace))
    exp_pace = pace + o_pace - lg_p
    base = (ortg + o_drtg - lg_o) * exp_pace / 100.0
    one = np.ones_like(base)
    return np.column_stack([one, base, one * home, one * b2b, one * o_b2b])


class TeamModel:
    """mode 'adj' = opponent-adjusted ratings (default); 'ewma' = simple recent-form averages."""

    def __init__(self, mode: str | None = None):
        self.mode = mode or os.environ.get("NBA_TEAM_MODEL", "adj")
        self.snap = None
        self.beta = None
        self.sd_margin = 12.0
        self.sd_total = 18.0
        self.state: dict = {}
        self.lg_ortg = 114.0
        self.lg_pace = 99.0

    @property
    def featcols(self):
        if self.mode == "adj":
            return ["adj_base"]
        return ["ortg_e", "o_drtg_e", "pace_e", "o_pace_e", "lg_ortg", "lg_pace"]

    @staticmethod
    def build_frame(con) -> pd.DataFrame:
        df = pd.read_sql("SELECT * FROM team_box WHERE fga IS NOT NULL AND tov IS NOT NULL "
                         "ORDER BY game_date, game_id", con)
        df["poss"] = df.fga + 0.44 * df.fta - df.oreb + df.tov
        o = df[["game_id", "team_tri", "pts", "poss"]].rename(
            columns={"team_tri": "opp_tri", "pts": "o_pts", "poss": "o_poss"})
        df = df.merge(o, on=["game_id", "opp_tri"])
        df["pace"] = (df.poss + df.o_poss) / 2
        df["ortg"] = df.pts / df.pace * 100
        df["drtg"] = df.o_pts / df.pace * 100
        df = df.sort_values(["game_date", "game_id", "team_tri"]).reset_index(drop=True)
        g = df.groupby("team_tri", sort=False)
        for c in ("ortg", "drtg", "pace"):
            df[c + "_cur"] = g[c].transform(lambda s: s.ewm(halflife=EWM_HL_TEAM, min_periods=5).mean())
            df[c + "_e"] = g[c + "_cur"].shift(1)
        prev = g["game_date"].shift(1)
        rest = (pd.to_datetime(df.game_date) - pd.to_datetime(prev)).dt.days
        df["rest"] = rest.fillna(7).clip(upper=7)
        df["b2b"] = (df.rest == 1).astype(int)
        df["lg_ortg"] = df.ortg.rolling(900, min_periods=100).mean().shift(1)
        df["lg_pace"] = df.pace.rolling(900, min_periods=100).mean().shift(1)
        of = df[["game_id", "team_tri", "ortg_e", "drtg_e", "pace_e", "b2b"]].rename(
            columns={"team_tri": "o_team_tri", "ortg_e": "o_ortg_e", "drtg_e": "o_drtg_e",
                     "pace_e": "o_pace_e", "b2b": "o_b2b"})
        df = df.merge(of, left_on=["game_id", "opp_tri"], right_on=["game_id", "o_team_tri"])
        df = df.sort_values(["game_date", "game_id", "team_tri"]).reset_index(drop=True)
        df["adj_base"] = walk_forward_adjusted(df, sorted(df.team_tri.unique()))
        return df

    def _X(self, d):
        if self.mode == "adj":
            return feats_from_base(d.adj_base.values, d.is_home.values, d.b2b.values, d.o_b2b.values)
        return make_feats(d.ortg_e, d.o_drtg_e, d.pace_e, d.o_pace_e, d.lg_ortg, d.lg_pace,
                          d.is_home.values, d.b2b.values, d.o_b2b.values)

    def fit(self, df: pd.DataFrame, cutoff: str | None = None, lam=1.0):
        tr = df if cutoff is None else df[df.game_date < cutoff]
        tr = tr.dropna(subset=self.featcols)
        if len(tr) < 300:
            raise RuntimeError(f"Not enough history to fit team model ({len(tr)} rows). Run backfill first.")
        X, y = self._X(tr), tr.pts.values.astype(float)
        reg = lam * np.eye(X.shape[1])
        reg[0, 0] = 0
        self.beta = np.linalg.solve(X.T @ X + reg, X.T @ y)
        r = y - X @ self.beta
        tr = tr.assign(res=r)
        h, a = tr[tr.is_home == 1].set_index("game_id").res, tr[tr.is_home == 0].set_index("game_id").res
        j = pd.concat([h.rename("h"), a.rename("a")], axis=1).dropna()
        self.sd_margin = float((j.h - j.a).std())
        self.sd_total = float((j.h + j.a).std())
        # latest state per team (uses the *_cur columns, i.e. including the most recent game)
        if self.mode == "adj":
            hist = df if cutoff is None else df[df.game_date < cutoff]
            self.snap = rating_snapshot(hist, sorted(df.team_tri.unique()))
        self.lg_ortg = float(df.ortg.tail(900).mean())
        self.lg_pace = float(df.pace.tail(900).mean())
        for tri, g in df.groupby("team_tri"):
            last = g.iloc[-1]
            l10 = g.tail(10)
            self.state[tri] = dict(
                ortg=last.ortg_cur, drtg=last.drtg_cur, pace=last.pace_cur, last_date=last.game_date,
                n=len(g), l10_w=int((l10.pts > l10.o_pts).sum()), l10_l=int((l10.pts <= l10.o_pts).sum()),
                ppg10=float(l10.pts.mean()), opp_ppg10=float(l10.o_pts.mean()))
        return self

    def predict_rows(self, d: pd.DataFrame):
        return self._X(d) @ self.beta

    def _net(self, tri):
        """Opponent-adjusted net rating (points per 100 possessions vs an average team)."""
        if self.snap is None:
            return float("nan")
        i = self.snap["idx"][tri]
        return float(self.snap["O"][i] - self.snap["D"][i])

    def predict_game(self, home, away, game_date, inj_home=0.0, inj_away=0.0):
        sh, sa = self.state[home], self.state[away]
        gd = dt.date.fromisoformat(game_date)

        def b2b(s):
            return int((gd - dt.date.fromisoformat(s["last_date"])).days == 1)

        if self.mode == "adj":
            r = self.snap
            ih, ia = r["idx"][home], r["idx"][away]
            xh = feats_from_base([rating_pts(r, ih, ia, 1.0)], 1, b2b(sh), b2b(sa))
            xa = feats_from_base([rating_pts(r, ia, ih, 0.0)], 0, b2b(sa), b2b(sh))
        else:
            xh = make_feats([sh["ortg"]], [sa["drtg"]], [sh["pace"]], [sa["pace"]], self.lg_ortg, self.lg_pace,
                            1, b2b(sh), b2b(sa))
            xa = make_feats([sa["ortg"]], [sh["drtg"]], [sa["pace"]], [sh["pace"]], self.lg_ortg, self.lg_pace,
                            0, b2b(sa), b2b(sh))
        ph = float((xh @ self.beta)[0]) - inj_home
        pa = float((xa @ self.beta)[0]) - inj_away
        spread = ph - pa
        return dict(home_pts=ph, away_pts=pa, spread=spread, total=ph + pa,
                    home_win_prob=norm_cdf(spread / self.sd_margin),
                    exp_pace=(sh["pace"] + sa["pace"] - self.lg_pace),
                    home_net=self._net(home), away_net=self._net(away),
                    home_b2b=b2b(sh), away_b2b=b2b(sa))


# --------------------------------------------------------------------------------------
# Player model ------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------
STAT_LIST = ["minutes", "pts", "reb", "ast", "fg3m", "stl", "blk", "pra"]


def load_player_history(con, asof: dt.date, days=220):
    since = (asof - dt.timedelta(days=days)).isoformat()
    pb = pd.read_sql("SELECT game_id,game_date,player_id,player_name,name_key,team_tri,opp_tri,is_home,minutes,"
                     "pts,reb,ast,stl,blk,fg3m,starter FROM player_box WHERE game_date>=? AND game_date<? "
                     "AND minutes>0 ORDER BY game_date, game_id", con, params=(since, asof.isoformat()))
    pb["pra"] = pb.pts + pb.reb + pb.ast
    return pb


def player_summaries(pb: pd.DataFrame, asof: dt.date) -> pd.DataFrame:
    last5 = {t: set(g.game_id.drop_duplicates().tail(5)) for t, g in pb.groupby("team_tri")}
    rows = []
    for pid, g in pb.groupby("player_id"):
        if (asof - dt.date.fromisoformat(g.game_date.iloc[-1])).days > 25:
            continue
        g = g.tail(25)
        if len(g) < 5:
            continue
        tri = g.team_tri.iloc[-1]
        r = dict(player_id=pid, player_name=g.player_name.iloc[-1], name_key=g.name_key.iloc[-1], team_tri=tri,
                 n=len(g), apps5=len(set(g.game_id) & last5.get(tri, set())))
        for s in STAT_LIST:
            mu, sd = wavg(g[s].values, EWM_HL_PLAYER)
            r["m_" + s], r["s_" + s] = mu, sd
        st = g.starter.dropna().tail(10)
        r["start_rate"] = float(st.mean()) if len(st) else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def opp_factors(pb: pd.DataFrame) -> dict:
    """Shrunk multiplicative defence factors per (opp_tri, stat)."""
    recent = pb[pb.game_date >= (pd.to_datetime(pb.game_date.max()) - pd.Timedelta(days=100)).strftime("%Y-%m-%d")]
    agg = recent.groupby(["opp_tri", "game_id", "game_date"])[["pts", "reb", "ast", "fg3m", "stl", "blk", "pra"]] \
        .sum().reset_index().sort_values("game_date")
    league = agg[["pts", "reb", "ast", "fg3m", "stl", "blk", "pra"]].mean()
    out = {}
    for tri, g in agg.groupby("opp_tri"):
        g = g.tail(15)
        for s in league.index:
            mu, _ = wavg(g[s].values, 8)
            out[(tri, s)] = 1 + 0.5 * (mu / league[s] - 1) if league[s] > 0 else 1.0
    return out


def team_inj_adjust(summ: pd.DataFrame, tri: str, smap: dict) -> float:
    """Team points lost to absent players whose absence is NOT already baked into recent form."""
    adj = 0.0
    for r in summ[summ.team_tri == tri].itertuples():
        p = PROB_OUT.get(smap.get(tri, {}).get(r.name_key), 0.0)
        if p > 0 and r.apps5 >= 3:
            adj += INJ_PTS_FACTOR * p * r.m_pts
    return adj


def project_props(summ, games, smap, tm: TeamModel, ofac, pace_info):
    rows = []
    for g in games.itertuples():
        for tri, opp, home in ((g.home_tri, g.away_tri, 1), (g.away_tri, g.home_tri, 0)):
            team = summ[summ.team_tri == tri]
            if team.empty:
                continue
            status = {r.name_key: smap.get(tri, {}).get(r.name_key) for r in team.itertuples()}
            pout = {k: PROB_OUT.get(v, 0.0) for k, v in status.items()}
            # minutes redistribution for absences not already reflected in recent form
            missing = sum(pout[r.name_key] * r.m_minutes for r in team.itertuples()
                          if r.apps5 >= 3 and r.m_minutes >= 10)
            pool = team[(team.name_key.map(pout) < 1) & (team.m_minutes >= 8)]
            pool_min = float((pool.m_minutes * (1 - pool.name_key.map(pout))).sum()) or 1.0
            pf = 1.0
            if tri in tm.state and opp in tm.state:
                pf = (tm.state[opp]["pace"] + tm.state[tri]["pace"] - tm.lg_pace) / tm.state[tri]["pace"]
                pf = 1 + 0.7 * (pf - 1)
            for r in team.itertuples():
                if pout[r.name_key] >= 1.0 or r.m_minutes < 8:
                    continue
                bump = min(6.0, 0.6 * missing * r.m_minutes / pool_min) if r.m_minutes >= 8 else 0.0
                pm = min(40.0, r.m_minutes + bump)
                for market, s in STAT_COL.items():
                    mu_pm = getattr(r, "m_" + s) / r.m_minutes
                    proj = mu_pm * pm * ofac.get((opp, s), 1.0) * (pf if s != "minutes" else 1.0)
                    sd = max(getattr(r, "s_" + s) * math.sqrt(pm / r.m_minutes), 0.6 * math.sqrt(max(proj, 0.3)))
                    rows.append(dict(game_id=g.game_id, game_date=g.game_date, home_tri=g.home_tri, away_tri=g.away_tri,
                                     team_tri=tri, opp_tri=opp, player_name=r.player_name, name_key=r.name_key,
                                     market=market, proj=proj, sd=sd, proj_minutes=pm,
                                     p_play=1 - pout[r.name_key], status=status[r.name_key] or ""))
    return pd.DataFrame(rows)


def attach_lines(con, pp: pd.DataFrame, asof: dt.date) -> pd.DataFrame:
    if pp.empty:
        return pp
    pr = pd.read_sql("SELECT * FROM props WHERE game_date>=? AND over_price IS NOT NULL AND under_price IS NOT NULL",
                     con, params=(asof.isoformat(),))
    cols = ["line", "model_p_over", "novig_p_over", "edge", "pick", "best_price", "best_book", "ev"]
    if pr.empty:
        for c in cols:
            pp[c] = np.nan if c not in ("pick", "best_book") else ""
        return pp
    pr = pr.sort_values("snapshot_ts").groupby(
        ["game_date", "home_tri", "away_tri", "name_key", "market", "bookmaker", "line"], as_index=False).last()
    pr["imp_o"] = pr.over_price.map(american_to_prob)
    pr["imp_u"] = pr.under_price.map(american_to_prob)
    out = []
    for key, g in pr.groupby(["game_date", "home_tri", "away_tri", "name_key", "market"]):
        cons = g.line.mode().min()
        c = g[g.line == cons]
        nv = float((c.imp_o / (c.imp_o + c.imp_u)).mean())
        bo, bu = c.loc[c.over_price.map(american_to_dec).idxmax()], c.loc[c.under_price.map(american_to_dec).idxmax()]
        out.append(dict(game_date=key[0], home_tri=key[1], away_tri=key[2], name_key=key[3], market=key[4],
                        line=cons, novig_p_over=nv, best_over=bo.over_price, best_over_book=bo.bookmaker,
                        best_under=bu.under_price, best_under_book=bu.bookmaker))
    cons = pd.DataFrame(out)
    m = pp.merge(cons, on=["game_date", "home_tri", "away_tri", "name_key", "market"], how="left")
    z = (m.line - m.proj) / m.sd
    m["model_p_over"] = 1 - z.map(lambda v: norm_cdf(v) if pd.notna(v) else np.nan)
    m["edge"] = m.model_p_over - m.novig_p_over
    m["pick"] = np.where(m.edge.isna(), "", np.where(m.edge >= 0, "OVER", "UNDER"))
    over = m.pick == "OVER"
    m["best_price"] = np.where(over, m.best_over, m.best_under)
    m["best_book"] = np.where(over, m.best_over_book, m.best_under_book)
    pwin = np.where(over, m.model_p_over, 1 - m.model_p_over)
    dec = pd.Series(m.best_price).map(lambda v: american_to_dec(v) if pd.notna(v) else np.nan)
    m["ev"] = pwin * (dec - 1) - (1 - pwin)
    m.loc[m.edge.isna(), "ev"] = np.nan
    return m.drop(columns=["best_over", "best_under", "best_over_book", "best_under_book"])


# --------------------------------------------------------------------------------------
# Lineups ------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------
def fetch_official_lineups(con, games: pd.DataFrame):
    games = games[games.game_id.str.len().eq(10) & games.game_id.str.startswith("00")]
    if games.empty:
        return  # ESPN ids: official starters are not available pre-game, projected lineups are used
    ts = et_now().strftime("%Y-%m-%d %H:%M")
    n = 0
    for g in games.itertuples():
        try:
            j = get_json(CDN_BOX.format(gid=g.game_id), headers=CDN_HEADERS, allow_404=True, retries=1)
        except Exception:  # noqa: BLE001
            continue
        if not j:
            continue
        _, _, _, lu = parse_cdn_box(j, g.game_date, g.season)
        for tri, grp in (lu.groupby("team_tri") if len(lu) else []):
            if len(grp) >= 5:
                grp = grp.assign(source="official", asof_ts=ts)
                upsert(con, "lineups", grp[["game_id", "team_tri", "name_key", "player_name", "is_starter",
                                            "source", "asof_ts"]],
                       ["game_id", "team_tri", "name_key", "source"])
                n += 1
    log.info("Official lineups available for %d team-games", n)


def projected_lineup(summ: pd.DataFrame, tri: str, smap: dict):
    t = summ[summ.team_tri == tri].copy()
    t["p_out"] = t.name_key.map(lambda k: PROB_OUT.get(smap.get(tri, {}).get(k), 0.0))
    t = t[t.p_out < 0.5]
    key = t.start_rate.fillna(-1) if t.start_rate.notna().any() else t.m_minutes
    return t.assign(_k=key).sort_values(["_k", "m_minutes"], ascending=False).head(5)


def build_lineup_table(con, games, summ, smap):
    rows = []
    for g in games.itertuples():
        off = pd.read_sql("SELECT team_tri,player_name FROM lineups WHERE game_id=? AND source='official'",
                          con, params=(g.game_id,))
        for tri in (g.away_tri, g.home_tri):
            o = off[off.team_tri == tri].player_name.tolist()
            if len(o) >= 5:
                src, starters = "official", o
            else:
                src, starters = "projected", projected_lineup(summ, tri, smap).player_name.tolist()
            flags = {k: v for k, v in smap.get(tri, {}).items() if v in ("Out", "Doubtful", "Questionable")}
            names = dict(zip(summ.name_key, summ.player_name))
            rows.append(dict(game_date=g.game_date, game_id=g.game_id, matchup=f"{g.away_tri}@{g.home_tri}",
                             team=tri, source=src, starters="; ".join(starters),
                             injuries="; ".join(f"{names.get(k, k)} ({v})" for k, v in flags.items())))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Predict + report ------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------
def cmd_predict(con, asof: dt.date | None = None, days=2, out_dir: Path = OUT_DIR, quiet=False):
    asof = asof or et_now().date()
    out_dir.mkdir(parents=True, exist_ok=True)
    games = pd.read_sql("SELECT * FROM games WHERE status<3 AND game_date BETWEEN ? AND ? ORDER BY game_date, tip_utc",
                        con, params=(asof.isoformat(), (asof + dt.timedelta(days=days - 1)).isoformat()))
    if games.empty:
        log.info("No upcoming games between %s and +%d day(s)", asof, days - 1)
        return None, None, None
    tf = TeamModel.build_frame(con)
    tm = TeamModel().fit(tf, cutoff=asof.isoformat())
    pb = load_player_history(con, asof)
    summ = player_summaries(pb, asof)
    smap = injury_status_map(con, dt.datetime.combine(asof, dt.time(23, 59), tzinfo=ET) if asof != et_now().date()
                             else et_now())
    fetch_official_lineups(con, games) if not quiet else None

    # games
    grows = []
    for g in games.itertuples():
        if g.home_tri not in tm.state or g.away_tri not in tm.state:
            continue
        p = tm.predict_game(g.home_tri, g.away_tri, g.game_date,
                            team_inj_adjust(summ, g.home_tri, smap), team_inj_adjust(summ, g.away_tri, smap))
        sh, sa = tm.state[g.home_tri], tm.state[g.away_tri]
        grows.append(dict(
            game_date=g.game_date, game_id=g.game_id, away=g.away_tri, home=g.home_tri,
            away_pts=round(p["away_pts"], 1), home_pts=round(p["home_pts"], 1),
            spread_home=round(-p["spread"], 1), total=round(p["total"], 1),
            home_win_prob=round(p["home_win_prob"], 3), exp_pace=round(p["exp_pace"], 1),
            home_b2b=p["home_b2b"], away_b2b=p["away_b2b"],
            home_net=round(p["home_net"], 1), away_net=round(p["away_net"], 1),
            home_ortg=round(sh["ortg"], 1), home_drtg=round(sh["drtg"], 1), home_l10=f"{sh['l10_w']}-{sh['l10_l']}",
            away_ortg=round(sa["ortg"], 1), away_drtg=round(sa["drtg"], 1), away_l10=f"{sa['l10_w']}-{sa['l10_l']}"))
    gp = pd.DataFrame(grows)

    # props
    ofac = opp_factors(pb)
    pp = project_props(summ, games, smap, tm, ofac, None)
    pp = attach_lines(con, pp, asof)
    lu = build_lineup_table(con, games, summ, smap)

    run = asof.isoformat()
    gp.to_csv(out_dir / f"predictions_games_{run}.csv", index=False)
    lu.to_csv(out_dir / f"lineups_{run}.csv", index=False)
    pp_out = pp.drop(columns=["game_id", "home_tri", "away_tri"], errors="ignore").copy()
    num = pp_out.select_dtypes("number").columns
    pp_out[num] = pp_out[num].round(3)
    pp_out.to_csv(out_dir / f"predictions_props_{run}.csv", index=False)

    con.execute("DELETE FROM pred_games WHERE run_date=?", (run,))
    con.execute("DELETE FROM pred_props WHERE run_date=?", (run,))
    if len(gp):
        upsert(con, "pred_games", gp.assign(run_date=run, spread=gp.spread_home).rename(
            columns={"home": "home_tri", "away": "away_tri"})[
            ["run_date", "game_id", "game_date", "home_tri", "away_tri", "home_pts", "away_pts", "spread",
             "total", "home_win_prob", "exp_pace"]], ["run_date", "game_id"])
    if len(pp):
        keep = pp.assign(run_date=run)[["run_date", "game_date", "team_tri", "opp_tri", "player_name", "name_key",
                                        "market", "proj", "sd", "proj_minutes", "p_play", "line", "model_p_over",
                                        "novig_p_over", "edge", "pick", "best_price", "ev"]]
        upsert(con, "pred_props", keep, ["run_date", "game_date", "name_key", "market"])
    write_report(out_dir / f"report_{run}.html", run, gp, pp, lu, tm)
    log.info("Wrote predictions for %d games, %d player-market projections -> %s", len(gp), len(pp), out_dir)
    return gp, pp, lu


def write_report(path: Path, run, gp, pp, lu, tm):
    css = ("<style>body{font:14px system-ui;margin:24px;color:#222}table{border-collapse:collapse;margin:8px 0 24px}"
           "td,th{border:1px solid #ddd;padding:4px 8px;text-align:right}th{background:#f3f3f3}"
           "td:first-child,th:first-child{text-align:left}h1,h2{margin:16px 0 4px}small{color:#666}</style>")
    parts = [f"<html><head><meta charset='utf-8'><title>NBA predictions {run}</title>{css}</head><body>",
             f"<h1>NBA predictions - {run}</h1>",
             f"<small>Model: ridge regression on opponent-adjusted offence/defence/pace ratings (default) with rest and home court. Margin sd {tm.sd_margin:.1f}, "
             f"total sd {tm.sd_total:.1f}. Spread is from the home team's view (negative = home favoured). "
             "Projections are statistical estimates, not betting advice.</small>",
             "<h2>Games</h2>", gp.to_html(index=False, border=0) if len(gp) else "<p>none</p>", "<h2>Lineups & injuries</h2>",
             lu.to_html(index=False, border=0)]
    if len(pp):
        if pp.line.notna().any():
            top = pp[pp.edge.notna() & (pp.p_play >= 0.6)].assign(a=lambda d: d.edge.abs()).sort_values("a", ascending=False).head(40)
            show = top[["game_date", "player_name", "team_tri", "opp_tri", "market", "proj", "sd", "line", "pick",
                        "model_p_over", "novig_p_over", "edge", "best_price", "best_book", "ev", "p_play"]].round(3)
            parts += ["<h2>Largest model-vs-market gaps</h2>", show.to_html(index=False, border=0)]
        top_pts = pp[(pp.market == "points") & (pp.p_play >= 0.6)].sort_values("proj", ascending=False).head(30)
        parts += ["<h2>Top projected scorers</h2>",
                  top_pts[["game_date", "player_name", "team_tri", "opp_tri", "proj_minutes", "proj", "sd", "p_play",
                           "status"]].round(2).to_html(index=False, border=0)]
    parts.append("</body></html>")
    path.write_text("\n".join(parts), encoding="utf-8")
    (path.parent / "index.html").write_text("\n".join(parts), encoding="utf-8")


# --------------------------------------------------------------------------------------
# Backtests -----------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------
def _team_backtest(df, cutoff, mode):
    tm = TeamModel(mode).fit(df, cutoff=cutoff)
    te = df[(df.game_date >= cutoff)].dropna(subset=tm.featcols).copy()
    te["pred"] = tm.predict_rows(te)
    h, a = te[te.is_home == 1].set_index("game_id"), te[te.is_home == 0].set_index("game_id")
    j = h.join(a, lsuffix="_h", rsuffix="_a", how="inner")
    m_a, m_p = j.pts_h - j.pts_a, j.pred_h - j.pred_a
    t_a, t_p = j.pts_h + j.pts_a, j.pred_h + j.pred_a
    return dict(n=len(j), margin=float(np.abs(m_a - m_p).mean()), total=float(np.abs(t_a - t_p).mean()),
                acc=float(((m_p > 0) == (m_a > 0)).mean()), m_a=m_a, t_a=t_a)


def cmd_backtest(con, test_days=120, n_props=3000):
    df = TeamModel.build_frame(con)
    last = pd.to_datetime(df.game_date.max())
    cutoff = (last - pd.Timedelta(days=test_days)).strftime("%Y-%m-%d")
    res = {m: _team_backtest(df, cutoff, m) for m in ("ewma", "adj")}
    tr = df[df.game_date < cutoff]
    th, ta = tr[tr.is_home == 1].set_index("game_id").pts, tr[tr.is_home == 0].set_index("game_id").pts
    base_m, base_t = float((th - ta.reindex(th.index)).mean()), float((th + ta.reindex(th.index)).mean())
    e = res["adj"]
    print(f"\nTEAM MODEL backtest: train < {cutoff}; tested on {e['n']} later games (model never saw them)")
    print(f"  {'':34s}{'margin MAE':>11s}{'total MAE':>11s}{'winner acc':>12s}")
    print(f"  {'naive (league average)':34s}{np.abs(e['m_a'] - base_m).mean():11.2f}{np.abs(e['t_a'] - base_t).mean():11.2f}{'':>12s}")
    print(f"  {'simple recent form (old model)':34s}{res['ewma']['margin']:11.2f}{res['ewma']['total']:11.2f}{res['ewma']['acc']:12.3f}")
    print(f"  {'opponent-adjusted (new model)':34s}{res['adj']['margin']:11.2f}{res['adj']['total']:11.2f}{res['adj']['acc']:12.3f}")
    better = res["adj"]["margin"] <= res["ewma"]["margin"]
    print(f"  -> {'new model is better on margin' if better else 'old model is better on margin: consider NBA_TEAM_MODEL=ewma'}")

    pr = pd.read_sql("SELECT game_date,name_key,market,line FROM props WHERE line IS NOT NULL", con)
    if pr.empty:
        print("\nPROP MODEL backtest: no stored prop lines yet (run props / props-backfill first).")
        return
    pr = pr.groupby(["game_date", "name_key", "market"], as_index=False).line.median()
    pr = pr.sample(min(n_props, len(pr)), random_state=1)
    pb = pd.read_sql("SELECT game_date,name_key,minutes,pts,reb,ast,stl,blk,fg3m FROM player_box WHERE minutes>0 "
                     "ORDER BY game_date", con)
    pb["pra"] = pb.pts + pb.reb + pb.ast
    hist = {k: g for k, g in pb.groupby("name_key")}
    res = []
    for r in pr.itertuples():
        g = hist.get(r.name_key)
        s = STAT_COL.get(r.market)
        if g is None or s is None:
            continue
        i = g.game_date.searchsorted(r.game_date)
        past = g.iloc[max(0, i - 25):i]
        act = g[g.game_date == r.game_date]
        if len(past) < 5 or act.empty or (pd.to_datetime(r.game_date) - pd.to_datetime(past.game_date.iloc[-1])).days > 25:
            continue
        mu, sd = wavg(past[s].values, EWM_HL_PLAYER)
        sd = max(sd, 0.6 * math.sqrt(max(mu, 0.3)))
        y = float(act[s].iloc[0])
        res.append(dict(market=r.market, line=r.line, mu=mu, p_over=1 - norm_cdf((r.line - mu) / sd), y=y))
    d = pd.DataFrame(res)
    if d.empty:
        print("\nPROP MODEL backtest: no overlap between lines and box scores.")
        return
    d = d[d.y != d.line]
    d["over"] = d.y > d.line
    print(f"\nPROP MODEL backtest (baseline model: weighted recent form, no opp/injury adj), {len(d)} lines")
    print(f"  MAE model {np.abs(d.y - d.mu).mean():.2f}  vs line {np.abs(d.y - d.line).mean():.2f}")
    for thr in (0.0, 0.05, 0.10):
        s = d[(d.p_over - 0.5).abs() >= thr]
        if len(s):
            hit = ((s.p_over > 0.5) == s.over).mean()
            print(f"  |p-0.5|>={thr:.2f}: {len(s):5d} picks, hit rate {hit:.3f}  (breakeven at -110 ~ 0.524)")


# --------------------------------------------------------------------------------------
# Orchestration ---------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------
def safe(label, fn, *a, **k):
    try:
        return fn(*a, **k)
    except Exception as e:  # noqa: BLE001
        log.warning("%s failed: %s", label, e)


def cmd_update(con, starter_days=14):
    safe("schedule", refresh_schedule, con)
    safe("box scores", fetch_missing_boxes, con, starter_days)
    safe("injury report", fetch_injuries, con)
    safe("prop lines", fetch_props, con)


def cmd_daily(con, days=2):
    cmd_update(con)
    cmd_predict(con, days=days)


# --------------------------------------------------------------------------------------
# Offline self-test ---------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------
SAMPLE_INJURY_TEXT = """Injury Report: 12/21/26 05:30 PM
Page 1 of 2
Game Date Game Time Matchup Team Player Name Current Status Reason
12/21/2026 07:00 (ET) BOS@NYK Boston Celtics Tatum, Jayson Out Injury/Illness - Right Achilles; Repair
White, Derrick Questionable Injury/Illness - Right Calf;
Contusion
Pippen Jr., Scotty Out G League - Two-Way
New York Knicks Brunson, Jalen Probable Injury/Illness - Left Ankle; Sprain
Injury Report: 12/21/26 05:30 PM
Page 2 of 2
08:00 (ET) CHI@MIA Chicago Bulls Collins, Zach Available -
Miami Heat NOT YET SUBMITTED
"""


def cmd_selftest():
    import tempfile
    rng = np.random.default_rng(7)
    tmp = Path(tempfile.mkdtemp())
    con = connect(str(tmp / "t.db"))

    # 1) injury parser
    inj = parse_injury_text(SAMPLE_INJURY_TEXT, "2026-12-21 17:30")
    assert list(inj.player_name) == ["Jayson Tatum", "Derrick White", "Scotty Pippen Jr.", "Jalen Brunson", "Zach Collins"], inj
    assert list(inj.team_tri) == ["BOS", "BOS", "BOS", "NYK", "CHI"], inj.team_tri.tolist()
    assert inj.loc[1, "status"] == "Questionable" and "Contusion" in inj.loc[1, "reason"]
    assert inj.loc[0, "matchup"] == "BOS@NYK" and inj.loc[4, "game_time"] == "08:00"
    assert name_key("Nikola Jokić") == "nikola jokic" and name_key("Jaime Jaquez Jr.") == "jaime jaquez"
    print("OK injury parser:", len(inj), "rows")

    fake = {"game": {"gameId": "0022500001", "gameStatus": 3, "gameEt": "2025-10-21T19:30:00-04:00",
            "homeTeam": {"teamTricode": "BOS", "score": 110, "statistics": {"points": 110, "fieldGoalsMade": 40,
                "fieldGoalsAttempted": 85, "freeThrowsAttempted": 20, "reboundsOffensive": 9, "turnoversTotal": 12},
                "players": [{"personId": 1, "name": "Jayson Tatum", "starter": "1", "statistics": {"minutes": "PT34M12.00S", "points": 30,
                             "reboundsTotal": 8, "assists": 5, "threePointersMade": 4}},
                            {"personId": 2, "name": "Bench Guy", "starter": "0", "statistics": {"minutes": "", "points": 0}}]},
            "awayTeam": {"teamTricode": "NYK", "score": 100, "statistics": {"points": 100}, "players": []}}}
    st, tbx, pbx, lux = parse_cdn_box(fake, "2025-10-21", 2025)
    assert st == 3 and len(tbx) == 2 and len(pbx) == 1 and abs(pbx.minutes[0] - 34.2) < 0.01 and pbx.starter[0] == 1
    assert tbx.loc[tbx.team_tri == "BOS", "tov"].iloc[0] == 12 and len(lux) == 1
    assert next(cdn_game_ids(2025)) == "0022500001" and "0042500101" in set(cdn_game_ids(2025))
    print("OK cdn box parser")

    sb = {"events": [{"id": "401", "date": "2025-10-22T23:30Z", "season": {"year": 2026, "type": 2},
          "status": {"type": {"completed": True, "state": "post", "name": "STATUS_FINAL"}},
          "competitions": [{"competitors": [{"homeAway": "home", "team": {"abbreviation": "GS"}, "score": "110"},
                                            {"homeAway": "away", "team": {"abbreviation": "NY"}, "score": "100"}]}]},
          {"id": "402", "date": "2025-10-10T23:30Z", "season": {"year": 2026, "type": 1}, "status": {"type": {"completed": True}},
           "competitions": [{"competitors": []}]}]}
    meta_rows = parse_espn_scoreboard(sb)
    assert len(meta_rows) == 1 and meta_rows[0]["home_tri"] == "GSW" and meta_rows[0]["away_tri"] == "NYK"
    assert meta_rows[0]["game_date"] == "2025-10-22" and meta_rows[0]["status"] == 3 and meta_rows[0]["home_pts"] == 110
    labels = ["MIN", "PTS", "FG", "3PT", "FT", "REB", "AST", "TO", "STL", "BLK", "OREB", "DREB", "PF", "+/-"]

    def ath(i, nm, starter=True):
        return {"athlete": {"id": str(i), "displayName": nm}, "starter": starter,
                "stats": ["30", "12", "4-9", "1-3", "3-4", "5", "3", "2", "1", "0", "1", "4", "2", "+3"]}
    summ_j = {"boxscore": {"players": [
        {"team": {"abbreviation": "GS"}, "statistics": [{"labels": labels, "athletes":
            [ath(i, f"Home P{i}", i <= 5) for i in range(1, 9)] + [{"athlete": {"id": "99", "displayName": "DNP"}, "didNotPlay": True, "stats": []}]}]},
        {"team": {"abbreviation": "NY"}, "statistics": [{"labels": labels, "athletes": [ath(20 + i, f"Away P{i}", i <= 5) for i in range(1, 9)]}]}]}}
    tbe, pbe = parse_espn_summary(summ_j, meta_rows[0])
    assert len(tbe) == 2 and len(pbe) == 16 and pbe.starter.sum() == 10 and tbe.pts.tolist() == [110, 100]
    assert (pbe.fgm.iloc[0], pbe.fga.iloc[0], pbe.fg3m.iloc[0], pbe.tov.iloc[0]) == (4, 9, 1, 2)
    print("OK ESPN parsers")

    try:
        from reportlab.lib.pagesizes import landscape, letter
        from reportlab.pdfgen import canvas
        import pdfplumber
        pdf_path = tmp / "inj.pdf"
        c = canvas.Canvas(str(pdf_path), pagesize=landscape(letter))
        X = dict(date=30, time=95, match=160, team=235, player=370, status=520, reason=600)

        def head(y):
            for k, lab in (("date", "Game Date"), ("time", "Game Time"), ("match", "Matchup"), ("team", "Team"),
                           ("player", "Player Name"), ("status", "Current Status"), ("reason", "Reason")):
                c.drawString(X[k], y, lab)

        def row(y, **kw):
            for k, v in kw.items():
                c.drawString(X[k], y, v)
        c.setFont("Helvetica", 8)
        c.drawString(30, 580, "Injury Report: 12/21/26 09:15 PM")
        head(560)
        row(545, date="12/21/2026", time="07:00 (ET)", match="BOS@NYK", team="Boston Celtics",
            player="Tatum, Jayson", status="Out", reason="Injury/Illness - Right Achilles; Repair")
        row(533, player="White, Derrick", status="Questionable", reason="Injury/Illness - Right Calf;")
        row(523, reason="Contusion")
        row(511, player="Pippen Jr., Scotty", status="Out", reason="G League - Two-Way")
        row(499, team="New York Knicks", player="Brunson, Jalen", status="Probable", reason="Injury/Illness - Left Ankle; Sprain")
        row(487, team="Toronto Raptors NOT YET SUBMITTED")
        row(470, time="08:00 (ET)", match="POR@DET", team="Portland Trail", player="Clingan, Donovan",
            status="Questionable", reason="Injury/Illness - Left Lower Leg;")
        row(460, team="Blazers", reason="Contusion")
        row(448, player="Avdija, Deni", status="Available", reason="Injury/Illness - Back; Soreness")
        row(436, team="Detroit Pistons", player="Cunningham, Cade", status="Out", reason="Injury/Illness - Left Knee")
        c.drawString(30, 20, "Page 1 of 1")
        c.save()
        with pdfplumber.open(str(pdf_path)) as pdf:
            pgs = [[dict(text=w["text"], x0=w["x0"], top=w["top"]) for w in pg.extract_words(x_tolerance=2, y_tolerance=2)]
                   for pg in pdf.pages]
        got = parse_injury_words(pgs, "2026-12-21 21:15")
        want = [("BOS", "Jayson Tatum", "Out"), ("BOS", "Derrick White", "Questionable"),
                ("BOS", "Scotty Pippen Jr.", "Out"), ("NYK", "Jalen Brunson", "Probable"),
                ("POR", "Donovan Clingan", "Questionable"), ("POR", "Deni Avdija", "Available"),
                ("DET", "Cade Cunningham", "Out")]
        have = list(zip(got.team_tri, got.player_name, got.status))
        assert have == want, have
        assert "Contusion" in got.loc[1, "reason"] and got.loc[4, "matchup"] == "POR@DET" and got.loc[0, "game_date"] == "2026-12-21"
        print("OK injury PDF parser (real PDF, wrapped rows, wrapped team name, NOT YET SUBMITTED)")
    except ImportError:
        print("skip PDF test (reportlab not installed)")

    # 2) synthetic league
    tris = list(TEAMS)
    off = {t: rng.normal(0, 3) for t in tris}
    dfn = {t: rng.normal(0, 3) for t in tris}
    pc = {t: rng.normal(0, 2) for t in tris}
    mins = [34, 32, 30, 28, 26, 22, 18, 14, 10]
    prate = {t: [dict(pts=rng.uniform(.3, .75), reb=rng.uniform(.1, .35), ast=rng.uniform(.05, .3),
                      fg3m=rng.uniform(.03, .13), stl=.03, blk=.02) for _ in mins] for t in tris}
    start = dt.date(2024, 10, 22)
    day = start
    gid = 0
    tb, pbr, gm = [], [], []
    while day < start + dt.timedelta(days=420):
        order = list(rng.permutation(tris))
        for k in range(int(rng.integers(4, 8))):
            h, a = order[2 * k], order[2 * k + 1]
            gid += 1
            g_id = f"002{24 + (1 if day >= dt.date(2025, 10, 1) else 0):02d}{gid:05d}"
            poss = 99 + pc[h] + pc[a] + rng.normal(0, 3)
            pts = {h: max(80, (114 + off[h] - dfn[a] + 2.0 + rng.normal(0, 5)) * poss / 100),
                   a: max(80, (114 + off[a] - dfn[h] - 0.0 + rng.normal(0, 5)) * poss / 100)}
            for t, o, home in ((h, a, 1), (a, h, 0)):
                fga, fta, oreb = 88, 22, 10
                tov = poss - fga - 0.44 * fta + oreb
                tb.append(dict(game_id=g_id, team_tri=t, opp_tri=o, is_home=home, game_date=day.isoformat(),
                               season=day.year if day.month >= 9 else day.year - 1, minutes=240, pts=int(pts[t]),
                               fgm=40, fga=fga, fg3m=12, fg3a=34, ftm=17, fta=fta, oreb=oreb, dreb=33, reb=43,
                               ast=25, stl=7, blk=5, tov=int(round(tov)), pf=19, plus_minus=0))
                for i, (m0, rt) in enumerate(zip(mins, prate[t])):
                    m = float(np.clip(rng.normal(m0, 3), 4, 42))
                    row = dict(game_id=g_id, player_id=hash(t) % 1000 * 100 + i, player_name=f"Fn{t}{i} Ln{t}{i}",
                               name_key=name_key(f"Fn{t}{i} Ln{t}{i}"), team_tri=t, opp_tri=o, is_home=home,
                               game_date=day.isoformat(), season=tb[-1]["season"], minutes=m, starter=int(i < 5),
                               fgm=3, fga=7, fg3a=3, ftm=1, fta=2)
                    for s in ("pts", "reb", "ast", "fg3m", "stl", "blk"):
                        lam = rt[s] * m * (pts[t] / 110 if s == "pts" else 1)
                        row[s] = int(rng.poisson(lam))
                    row["tov"] = int(rng.poisson(1.5))
                    pbr.append(row)
            gm.append(dict(game_id=g_id, season=tb[-1]["season"], season_type="Regular Season",
                           game_date=day.isoformat(), tip_utc=None, status=3, home_tri=h, away_tri=a,
                           home_pts=int(pts[h]), away_pts=int(pts[a])))
        day += dt.timedelta(days=1)
    upsert(con, "team_box", pd.DataFrame(tb), ["game_id", "team_tri"])
    upsert(con, "player_box", pd.DataFrame(pbr), ["game_id", "player_id"])
    upsert(con, "games", pd.DataFrame(gm), ["game_id"])
    asof = day
    # upcoming games + injuries + prop lines
    order = list(rng.permutation(tris))
    ups = []
    for k in range(4):
        ups.append(dict(game_id=f"0022500{900 + k}", season=2025, season_type="Regular Season",
                        game_date=asof.isoformat(), tip_utc=None, status=1, home_tri=order[2 * k],
                        away_tri=order[2 * k + 1], home_pts=None, away_pts=None))
    upsert(con, "games", pd.DataFrame(ups), ["game_id"])
    star = ups[0]["home_tri"]
    inj_df = pd.DataFrame([dict(report_ts=(et_now() - dt.timedelta(hours=1)).strftime("%Y-%m-%d %H:%M"),
                                game_date=asof.isoformat(), game_time="07:00", matchup="X@Y", team_tri=star,
                                player_name=f"Fn{star}0 Ln{star}0", name_key=name_key(f"Fn{star}0 Ln{star}0"),
                                status="Out", reason="Injury/Illness - test")])
    upsert(con, "injuries", inj_df, ["report_ts", "team_tri", "name_key"])
    pl = []
    for u in ups:
        for t in (u["home_tri"], u["away_tri"]):
            for i in (1, 2, 3):
                nm = f"Fn{t}{i} Ln{t}{i}"
                for bk in ("bookA", "bookB"):
                    pl.append(dict(snapshot_ts="2026-12-21 15:00", game_date=asof.isoformat(), home_tri=u["home_tri"],
                                   away_tri=u["away_tri"], event_id=u["game_id"], player_name=nm, name_key=name_key(nm),
                                   market="points", bookmaker=bk, line=14.5, over_price=-115, under_price=-105))
    upsert(con, "props", pd.DataFrame(pl), ["snapshot_ts", "event_id", "name_key", "market", "bookmaker", "line"])

    # historical lines so the prop backtest path is exercised
    hist_rows = []
    for r in pbr[-600:]:
        hist_rows.append(dict(snapshot_ts=r["game_date"] + " 12:00", game_date=r["game_date"], home_tri=r["team_tri"],
                              away_tri=r["opp_tri"], event_id=r["game_id"], player_name=r["player_name"],
                              name_key=r["name_key"], market="points", bookmaker="bookA", line=round(r["pts"] + rng.normal(0, 4)) + 0.5,
                              over_price=-110, under_price=-110))
    upsert(con, "props", pd.DataFrame(hist_rows), ["snapshot_ts", "event_id", "name_key", "market", "bookmaker", "line"])

    # 3) predict (as_of = synthetic "today"), skip network lineup fetch
    gp, pp, lu = cmd_predict(con, asof=asof, days=1, out_dir=tmp / "out", quiet=True)
    assert len(gp) == 4 and gp.total.between(180, 260).all(), gp
    assert gp.home_win_prob.between(0.01, 0.99).all()
    assert not pp.empty and pp.line.notna().any() and pp.edge.notna().any()
    # injured player excluded; teammates' minutes bumped
    inj_key = name_key(f"Fn{star}0 Ln{star}0")
    assert inj_key not in set(pp.name_key), "Out player should be dropped from props"
    assert (tmp / "out" / f"report_{asof}.html").exists() and len(lu) == 8
    print("OK predict:", len(gp), "games,", len(pp), "prop rows,", int(pp.line.notna().sum()), "with lines")
    print(gp[["away", "home", "away_pts", "home_pts", "spread_home", "total", "home_win_prob"]].to_string(index=False))

    # 4) backtest on the synthetic data
    cmd_backtest(con, test_days=90, n_props=500)
    print("\nSELFTEST PASSED")


# --------------------------------------------------------------------------------------
# CLI ---------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("backfill", help="load historical box scores")
    s.add_argument("--first-season", type=int, default=FIRST_SEASON)
    s.add_argument("--source", choices=["auto", "stats", "cdn", "espn"], default="auto")
    s = sub.add_parser("update", help="daily data refresh")
    s.add_argument("--starter-days", type=int, default=14)
    s = sub.add_parser("predict", help="predict upcoming games")
    s.add_argument("--days", type=int, default=2)
    s.add_argument("--date", help="YYYY-MM-DD (default: today ET)")
    s = sub.add_parser("daily", help="update + predict + report")
    s.add_argument("--days", type=int, default=2)
    sub.add_parser("injuries", help="fetch latest injury report only")
    sub.add_parser("props", help="fetch current player-prop lines only")
    s = sub.add_parser("props-backfill", help="historical prop lines (costs Odds API credits)")
    s.add_argument("--start", default="2023-05-03")
    s.add_argument("--end", default=(et_now().date() - dt.timedelta(days=1)).isoformat())
    s.add_argument("--markets", default=",".join(DEFAULT_MARKETS))
    s.add_argument("--max-credits", type=int, default=20000)
    s = sub.add_parser("backtest")
    s.add_argument("--test-days", type=int, default=120)
    sub.add_parser("selftest")
    sub.add_parser("diagnose", help="show which data sites are reachable from this machine")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO, format="%(asctime)s %(message)s",
                        datefmt="%H:%M:%S")
    if a.cmd == "selftest":
        return cmd_selftest()
    if a.cmd == "diagnose":
        return cmd_diagnose()
    con = connect()
    if a.cmd == "backfill":
        cmd_backfill(con, a.first_season, a.source)
        safe("schedule", refresh_schedule, con)
        safe("cdn starters", fetch_missing_boxes, con, 30)
    elif a.cmd == "update":
        cmd_update(con, a.starter_days)
    elif a.cmd == "predict":
        cmd_predict(con, dt.date.fromisoformat(a.date) if a.date else None, a.days)
    elif a.cmd == "daily":
        cmd_daily(con, a.days)
    elif a.cmd == "injuries":
        fetch_injuries(con)
    elif a.cmd == "props":
        fetch_props(con)
    elif a.cmd == "props-backfill":
        cmd_props_backfill(con, a.start, a.end, a.markets.split(","), a.max_credits)
    elif a.cmd == "backtest":
        cmd_backtest(con, a.test_days)


if __name__ == "__main__":
    main()
