# NBA pipeline

One script, `nba_pipeline.py`, with a SQLite database (`nba.db`) behind it.

## Setup
```
pip install -r requirements.txt
export ODDS_API_KEY=...        # optional, needed for player-prop lines (the-odds-api.com)
python nba_pipeline.py selftest   # offline sanity check, no network needed
```

## First run (do this from your home/office connection)
```
python nba_pipeline.py backfill            # every team + player box score since the 2020-21 season
python nba_pipeline.py props-backfill --max-credits 20000   # optional, historical prop lines (paid credits)
python nba_pipeline.py backtest            # how accurate is the model on recent games?
```
`NBA_FIRST_SEASON=2021` changes the backfill start (2020 = the 2020-21 season).

## Every day
```
python nba_pipeline.py daily
```
Refreshes schedule, new box scores and starters, the latest official injury report, official lineups
(once posted, ~30 min before tip) or projected lineups, and prop lines. It then writes to `output/`:

| File | Contents |
|---|---|
| `predictions_games_DATE.csv` | predicted score, spread, total, home win %, pace, rest/B2B, team ratings, last-10 |
| `predictions_props_DATE.csv` | per player: projected points/rebounds/assists/threes/PRA/steals/blocks, sd, minutes, play probability, market line, model vs no-vig probability, edge, best price |
| `lineups_DATE.csv` | official (or projected) starters and who is Out/Doubtful/Questionable |
| `report_DATE.html` | the same, readable in a browser |

It is safe to run repeatedly. Run it once in the morning and again about 1 hour before the first tip,
because injury reports and lineups keep changing.

Cron example (server clock in US Eastern): `0 10,16 * * *  cd /path/nba && python nba_pipeline.py daily >> daily.log 2>&1`

## Things to know
* **Props are not on nba.com.** Prop lines come from The Odds API. Their historical player-prop data starts
  May 2023, and costs 10 credits per market per game, so a full backfill is large. `--max-credits` stops it
  and it resumes where it left off.
* **Network:** `stats.nba.com` (used only for the historical backfill) is widely reported to block cloud/datacenter IPs.
  Run the backfill from a normal home/office connection. The daily run uses `cdn.nba.com` and the injury PDFs.
* **Injury reports** are parsed from the official PDFs. The "reason" text can occasionally be wrapped imperfectly; status is what the model uses.
* **Model:** team scores use a ridge regression on exponentially-weighted offence/defence ratings and pace, rest and home court.
  Props use recent-form per-minute rates x projected minutes, adjusted for opponent, pace and teammate absences.
  Distributions are normal approximations. These are statistical estimates, not guarantees or betting advice.
* This code was tested offline (parser, model, props matching, backtest on a synthetic league) but **not against the live NBA endpoints**.
  If an endpoint changed shape, `daily` logs a warning for that step and carries on.

## No installs allowed? Run it online with GitHub Actions (free, browser only)
1. Make a free account at github.com and create a **new repository** (Public is simplest).
2. Upload everything in this folder, including the hidden `.github` folder (drag the whole folder onto the
   repo page, or use Add file > Create new file and type `.github/workflows/nba.yml` as the name, then paste the contents).
3. Optional, for prop lines: Settings > Secrets and variables > Actions > New secret, name `ODDS_API_KEY`.
4. Go to the **Actions** tab > "NBA pipeline" > Run workflow > choose **backfill**. First time only; wait for it to finish.
5. After that it runs by itself twice a day (15:00 and 22:00 UTC). You can also press Run workflow > **daily** any time.
6. To read the results: Settings > Pages > deploy from branch `main`, folder `/docs`. Your report is then at
   `https://YOURNAME.github.io/REPONAME/`. CSVs are in the `docs` folder of the repo.

The database lives in the Actions cache, which GitHub drops after 7 days without use. If that ever happens, just run **backfill** again.
Backfill automatically uses `cdn.nba.com` when `stats.nba.com` is blocked (`--source cdn` forces it).
