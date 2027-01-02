# APEX · F1 Telemetries

A local Python workstation for examining completed F1 sessions, forecasting qualifying and race results, and projecting both championships. The same car can be fast over one lap and uncompetitive over a stint. Apex therefore learns separate qualifying and race ratings, uses current-season form, and simulates the field together.

## Repository map

- `frontend/` holds the five browser views, styling and chart renderer.
- `backend/f1_telemetry/desk/` holds the HTTP server, forecasting models, data adapters, audit and replay.
- `data/` contains the offline history, calendar, circuit geometry and normalized 2026 weekend evidence.
- `tests/` covers model and API behavior.
- `.runtime/` contains ignored snapshots and local reports. `.venv/` contains the isolated Python environment.

## Start on a Mac

Run these commands from the repository root. Python 3.12 is the tested interpreter. The lockfile records the dependency resolution. The environment lives in `.venv` in this folder.

```sh
uv sync --locked --all-extras --python 3.12
.venv/bin/f1-desk refresh
.venv/bin/f1-desk serve
```

Open [Apex](http://127.0.0.1:8765). Use Ctrl+C in the serving terminal to stop it. The core installation needs only `uv sync --locked`. The dev extra installs tests and linting. The live extra installs FastF1. No API keys, external model endpoint, database service or cloud subscription are required. The bundled data supports an offline first forecast. Use Refresh for current information and Data sources for the last successful check per provider.

| View | How to read it |
| --- | --- |
| Dashboard | Choose a round. Inspect its circuit, weekend type, calendar date, weather outlook and top five race or pole probabilities. Completed rounds show results. The telemetry preview names the latest imported session, which can be at another venue. Read FIA decisions and Formula 1 headlines using the source switch. |
| Telemetry | Select a completed session and two drivers. The plot compares their fastest recorded laps by elapsed seconds. Hover to compare speed, throttle, brake, gear and RPM. The table includes sectors, median clean pace, compounds, stint lengths and pit times. Track conditions are the final available reading. |
| Predictions | The next race, lineup, available practice and Sprint timing, grid and conditions are selected automatically. The first screen shows the win and qualifying picks. Optional what-if controls at the bottom apply only to that race. |
| Replay | Follow every 2026 prediction from the previous result through practice and the FIA grid. Select a venue to read pre-race updates. |
| Championship | Read current points, expected totals, the 10th–90th percentile range, and the chance of winning each title. Points from completed races stay with the constructor that earned them. |

A driver with the highest chance to win can have a worse average finish than a more consistent driver. Probabilities are simulation frequencies. A 25% favorite still loses three times in four under that model.

## Forecasting concepts

- **Driver and car ratings** separate the driver’s form from the constructor’s performance. New results update both estimates. Circuit history adjusts them, with small samples weighted conservatively.
- **Race-level ranking** uses softmax to turn driver scores into probabilities that sum to one across the field. Qualifying, the race before qualifying, and the race after the grid is set use separate sets of weights.
- **Monte Carlo simulation** runs 5,000 possible race outcomes with variation in pace, rain, caution periods, tire wear, and pit stops. A driver's win probability is the fraction of simulations they win. Championship forecasts repeat the process across the remaining calendar and add points already earned.
- **Walk-forward evaluation** issues a forecast, reveals the result, and updates the model before the next race. The replay compares picks before practice, after practice, and with the official grid. The Brier score measures how closely the full probability distribution matches the result. Lower is better.

## Sources, imports and decisions

- [Formula 1 season announcement](https://corp.formula1.com/2027-calendar-announced-with-10-sprint-events/) and [race schedule](https://www.formula1.com/en/racing/2027) supply the bundled 2027 fallback. [Jolpica](https://github.com/jolpica/jolpica-f1) supplies schedule, results, qualifying and sprint tables. A shorter 2027 response retains the fallback. Check for cancellations before treating future totals as final.
- [Formula 1 directory](https://www.formula1.com/en/drivers) supplies provisional seats. A roster must have 20–26 unique entries with two per team. Without a valid directory, use the last cached field or the latest result. A directory can lag substitutions.
- [OpenF1](https://openf1.org/docs/) supplies archived timing. Refresh checks the latest session and fills missing practice, qualifying and Sprint archives near race day. When several sessions have passed, import earlier practice or qualifying explicitly using the session key from the sessions endpoint. Run these commands while the app is stopped, then start it or refresh. Data providers can delay, throttle or withhold individual channels.

```sh
.venv/bin/f1-desk import-session 10014
.venv/bin/f1-desk import-session 11436
```

These are Bahrain 2025 and Abu Dhabi 2026. The page loads the first two traces and fetches other drivers on demand. Practice or qualifying must match the venue and fall within four days of the event. Cached race traces from another weekend are historical observations only.

- [Open-Meteo](https://open-meteo.com/en/docs) supplies the next event's daily maximum precipitation probability, air temperature and wind inside 14 days. This is a daily proxy for the race window. Free public service terms apply to noncommercial use.
- [FIA decisions](https://www.fia.com/documents/championships/fia-formula-one-world-championship-14) and [Formula 1 news](https://www.formula1.com/en/latest) are review feeds. A rumor can be tested with team pace gain. An official decision can be recorded in `.runtime/decision-2027-1.json` for round one. Use the target year and round. Restart or refresh to apply it to the weekend and season. Remove the decision file to revert. Example only:

```json
{
  "source": "Illustrative decision for testing",
  "scenario": {"driver":"norris","penalty":3,"minimum_stops":2}
}
```

Optional `entries` replaces the entire round lineup with objects holding `id`, `team`, `name` and three-letter `code`. Use stable IDs from `/api/desk`. A `scenario.grid` is an array of all active IDs in order. Other fields include `rain` and `caution` in percent, `exclude`, `team`, `gain` between −1 and 1, and `stops` from 0 (automatic) to 3. A replacement or suspension applies only to the selected round. Never double-count a grid drop already included in an official grid.

- [FastF1](https://docs.fastf1.dev/livetiming.html) is optional for timing during an active session. Run `.venv/bin/f1-desk live` in a second terminal. It requests the public unauthenticated feed. Availability can be partial or empty. The dashboard polls every five seconds and hides snapshots older than 60 seconds. No paid fallback is configured.
- Circuit geometry is adapted from [Tomislav Bacinger's f1-circuits](https://github.com/bacinger/f1-circuits). See the [MIT notice](data/desk/circuits-license.md). This is an independent analysis project.

## Validation and operations

```sh
.venv/bin/pytest -q
.venv/bin/ruff check backend tests
.venv/bin/ruff format --check backend tests
.venv/bin/f1-desk evaluate --first 2024
.venv/bin/f1-desk replay
```

The evaluation fits the ranker on earlier events, freezes those coefficients, predicts each subsequent race and then updates the ratings and form records. The real entry list is assumed known. The post-qualifying test uses recorded grids. The audit uses generic assumptions without archived practice, weather or news. Inspect `.runtime/backtest.json` for race picks, data fingerprint, version and timestamps.

| Development check, March 2024 through December 2026 | Outcome |
| --- | --- |
| Previous winner baseline | 19 / 71 |
| Pre-qualifying race winner | 22 / 71 · 31.0% |
| Grid-aware race winner | 40 / 71 · 56.3% |
| First starter baseline | 42 / 71 · 59.2% |
| Fastest recorded Q3 pick | 23 / 69 · 33.3% |
| Field Brier score, pre / grid-aware | 0.840 / 0.614 |

The grid baseline won the top-pick comparison in this results-only audit. In the separate 23-round development replay, the FIA-grid forecast picked 16 winners and the front starter won 15 times. Development decisions used this period. Reserve subsequent races for prospective evaluation. The Brier score sums squared probability errors across all drivers, then averages across races. Lower is better. Changing the draw count, seed, data, or input order can flip close picks.

The app binds to loopback by default. `GET /health` checks readiness. `GET /api/desk?round=1` returns the snapshot. `POST /api/scenario/1` accepts JSON. `POST /api/refresh` checks providers with a three-minute cooldown. The dashboard requests a refresh every ten minutes while visible. Timing reads use `/api/live`, `/api/session/{key}` and `/api/trace/{key}/{number}`. Avoid concurrent CLI and browser refreshes. Keep the local decision files private.

Use `docker compose up --build` as an alternative local launch after stopping the Python server on port 8765. The image runs without root, uses a read-only root filesystem in Compose, and stores runtime snapshots in a separate named volume. Use the Refresh button inside the container deployment. The host's `.runtime` is separate. Stop with `docker compose down`. The workflow in `.github/workflows/checks.yml` runs verification and builds an image on push or pull request. The project targets a single local user. Cloud hosting would require a private ingress, TLS, authentication, storage and provider licensing review.
