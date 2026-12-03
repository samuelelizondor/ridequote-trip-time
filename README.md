# RideQuote Trip-Time Prediction

> RideQuote should invest in a gated, monitored trip-time pipeline instead of one-off notebooks, because its gates caught short quotes a notebook would have shipped.

Evidence: our first model passed every check on a random split (bias -0.70 min). On the time-ordered validation split it failed the `bias` gate (-1.64 min, limit -1.0), so it was not released.

## 1. Business case

### Context

Client: RideQuote NYC (hypothetical), a ride-booking app for New York City yellow taxis. Business unit: Pricing and Quotes product team.

Maturity: data MEDIUM (bookings and trips are logged daily, with no quality checks or versioning); tools LOW (quotes come from a zone-pair median table rebuilt by hand in SQL); processes and people LOW to MEDIUM (estimates; a small SQL and Python team, no models in production).

Owner after delivery: the data platform team runs the prediction service and retraining. The Pricing and Quotes product owner approves each release and owns the quote-accuracy KPI.

Target level: pipeline. Training is reproducible and tested, CI runs the tests and quality gates on every pull request, and the model is served through an API. Releases go through a reviewed pull request.

### Problem and baseline

Riders get unreliable trip-time quotes because today's quote is one fixed median per zone pair: the same time at 8 a.m. on a Tuesday as at 10 p.m. on a Saturday. The product team feels this as complaints and cancelled bookings. The lookup's average error is 4.9 min for morning pickups and 5.2 min at midday, against 3.5 min late in the evening (January 2024 validation trips).

Baseline (today's lookup, built from training trips only, scored on the time-ordered validation split, January 2024): on-time quotes (within ±3 min) 53.0%, big misses (more than 10 min off) 10.0%, mae 4.56 min, bias -2.22 min (quotes run short).

Source: NYC TLC yellow-taxi trips, used as a stand-in for RideQuote's logs.

### Goal and success metrics

Rule: the model must make at least 10% fewer errors than today's lookup on every metric: 10% lower `mae` and `big_miss_share`, and 10% fewer off-time trips (47.0% x 0.9 = 42.3%, so `on_time_share` >= 57.7%). Gate values are fixed in `config.yaml`. The model is not released if any gate fails.

| Type | Metric | Baseline | Threshold |
| --- | --- | --- | --- |
| Business KPI | Completed bookings, model vs lookup (client pilot) | about 90% (assumption) | +1.1 points |
| ML gate | `mae` | 4.56 min | <= 4.10 min |
| ML gate | `on_time_share` | 53.0% | >= 57.7% |
| ML gate | `big_miss_share` | 10.0% | <= 9.0% |
| ML gate | `bias` (mean of prediction minus actual) | -2.22 min | -1.0 to +2.0 min |
| ML gate | Test mae vs validation mae | n/a | <= 1.05 x validation |

The bias range is asymmetric because short quotes make riders late. The ±3 min tolerance and the bias range are assumptions for the product owner to confirm. Limit: under 0.2 s per quote (about 24 ms measured).

Current model (reproduced by the modular pipeline, `python -m src.main`): validation mae 3.55, on-time 58.6%, big misses 5.4%, bias -0.86. All five gates pass on the validation and test splits. Final check (March 2024, held back and scored once with the released model, `notebooks/final_check_2024_03.ipynb`): mae 3.79, on-time 57.6%, big misses 6.7%, bias -1.13. Two gates are not met: `bias` (limit -1.0) and `on_time_share` (57.7%). Quotes drifted short one month after validation, the risk listed below; nothing was retuned on this result.

Releases: 1.0.1 shipped a plain-mean baseline (the same gradient boosting with squared-error loss: validation mae 3.58, on-time 58.3%, big misses 5.5%, bias -0.93, all gates met); 1.1.0 ships the quantile model above, promoted because it beats the baseline on every validation metric. See the [Changelog](#changelog).

### Solution

The rider sees an estimated trip time in minutes on the booking screen, to decide whether to book now and when to leave. The model predicts `duration_min` in real time on each quote request, using gradient boosting aimed slightly above the median (quantile 0.58), because short quotes are the pain.

Inputs, all known at booking: pickup and drop-off zone, requested pickup time and passenger count. Derived from these: zone distance, borough, airport flags and typical times per route and time of day, learned from training trips only.

Bookings with an unknown pickup or drop-off zone are still quoted by the model, with the missing distance filled in from training data. If the model service is down, the app would fall back to today's lookup quote; that fallback is part of the production plan, not this pipeline. If a zone pair was rarely seen in training, the screen shows a range instead of a single number. The estimate is information only: it sets no price or dispatch order.

### Data

Source: NYC TLC yellow-taxi trip records and zone table, as a stand-in for RideQuote's logs (owned by the data platform team). January 2024: 200,000 sampled trips, 193,136 after cleaning, split by time 70/15/15. February 2024 (20,000 trips) is replayed as new bookings; March 2024 is the final check.

Label: `duration_min` = drop-off time minus pickup time, known when the trip ends.

Cleaning (fixed in config): trips under 1 min or over 180 min, in unknown zones, with zero meter distance or over 100 km/h are dropped (3.4% of trips). The same rule applies to the model and the baseline. No booking is dropped at prediction time.

Data contract: booking-time inputs only. Meter distance, fares, vendor and rate code are never inputs, and validation rejects any extra column.

Personal data: the public TLC data has none (zone level only). In RideQuote's logs, addresses are converted to zone IDs before reaching the pipeline, and no rider ID is used.

### Value, cost and risks

Benefit (February 2024, preliminary, stand-in data): against today's lookup, mae 3.51 vs 4.38 min, on-time 59.2% vs 54.3%, big misses 5.1% vs 9.3% (45% fewer). Against a cheaper zone-pair x time-of-day lookup, mae is still 17% lower.

Cost (estimates): about 105,000 EUR to build and release (131 person-days) and about 11,000 EUR to run in year one.

Break-even scenario (assumptions: 3 EUR per completed booking, 300,000 bookings per month): about 3,200 extra completed bookings per month (+1.1 points) pays back in 12 months. The client tests this in a pilot where 10% of riders see the model's quotes, and stops if the gain is not reached.

| Risk | Mitigation |
| --- | --- |
| Small on-time margin | Pilot stage acts as a gate; one-switch rollback to the lookup |
| Quotes drifting short over time | Weekly bias monitoring; retraining on recent months |
| Weaker quality in outer boroughs (Queens bias -2.2) | Report gates per borough; show a range there until bias passes |
| Bad or changed input data | Validation stops the run; bookings with unknown zones still get a model quote, with the distance filled in |
| Service down or slow | 0.2 s timeout with automatic fallback to the lookup |

Scales to: green taxis and for-hire vehicles, and other cities with zone-based trip logs.

### Open gaps

- March 2024 final check misses the `bias` and `on_time_share` gates: retrain on recent months and monitor bias weekly before any pilot (product owner decides the release)
- Validate on RideQuote's own trips, including the requested pickup time
- Product owner to confirm the ±3 min tolerance, bias range and 10% rule
- Pilot to confirm the break-even assumptions
- Check performance on summer trips before the first summer
- Not implemented in this project (production plan): the client pilot, lookup fallback when the model is down, monthly retraining, per-borough monitoring, range display and summer check

## 2. How to use

RideQuote's trip-time pipeline: one command loads, cleans, validates, splits by time, trains, checks the quality gates and quotes new bookings. The business case above explains why.

### Live links

| What | Link |
| --- | --- |
| Live API (Render): try it at `/docs` | [ridequote-trip-time.onrender.com/docs](https://ridequote-trip-time.onrender.com/docs) |
| Experiment tracking and model registry (W&B) | [wandb.ai/samuelelizondor-mlops/ridequote-trip-time](https://wandb.ai/samuelelizondor-mlops/ridequote-trip-time) |
| Data versions (DagsHub) | [dagshub.com/samuelelizondor/ridequote-trip-time](https://dagshub.com/samuelelizondor/ridequote-trip-time) |
| Releases and their images | [GitHub Releases](https://github.com/samuelelizondor/ridequote-trip-time/releases), [GHCR package](https://github.com/samuelelizondor/ridequote-trip-time/pkgs/container/ridequote-trip-time) |

### Install

```bash
conda install -n base -c conda-forge conda-lock
conda-lock install -n ridequote-trip-time conda-lock.yml
conda activate ridequote-trip-time
cp .env.example .env
```

`conda-lock.yml` pins every package for Linux (Docker, CI, Render) and Apple Silicon Macs, so the laptop runs what the image runs. `environment.yml` is the readable list it is generated from; after changing it, regenerate the lock and commit both: `conda-lock lock -f environment.yml -p linux-64 -p linux-aarch64 -p osx-arm64`.

Fill in `.env` with your W&B API key ([wandb.ai/authorize](https://wandb.ai/authorize)) and W&B username. `.env` is git-ignored. To run without W&B, set `WANDB_MODE=disabled` there instead.

### Data

The data lives on [DagsHub](https://dagshub.com/samuelelizondor/ridequote-trip-time), versioned with DVC. Git keeps only the small `.dvc` pointer files; the CSVs themselves are git-ignored. DagsHub's DVC storage asks for a login even to read: copy `.dvc/config.local.example` to `.dvc/config.local` and put your DagsHub username and token ([dagshub.com/user/settings/tokens](https://dagshub.com/user/settings/tokens)) in it. Git ignores `config.local`, so the token stays on your laptop. Then fetch the versions recorded in this commit:

```bash
cp .dvc/config.local.example .dvc/config.local
dvc pull
```

This places the files at the paths set in `config.yaml`:

- `data/raw/yellow_trips_2024_01.csv` (training trips)
- `data/reference/taxi_zones.csv` (zone table)
- `data/inference/new_bookings_2024_02.csv` (new bookings to quote)
- `data/final_check/yellow_trips_2024_03.csv` (March final check, used only by the notebook)

### Run

```bash
dvc repro
```

`dvc repro` runs `python -m src.main` when the code, `config.yaml` or the data changed since `dvc.lock` was written, then updates `dvc.lock`; commit it with the change. `python -m src.main` still runs the pipeline directly.

Writes `data/processed/clean.csv`, `models/model.joblib` and `reports/predictions.csv`, and logs every step to the terminal and `logs/pipeline.log`. Bad data, or any gate not met (the four validation gates or the test gate), stops the run with exit code 1. A blocked run logs "Release blocked" and saves no model and no quotes. `dvc repro` deletes the old outputs before it runs, so a blocked run leaves no model behind, and `dvc.lock` is not updated.

Every run is tracked in the W&B project `ridequote-trip-time`: the settings, the Git commit, the raw data's md5 (from its `.dvc` pointer), validation and test metrics, and each gate's result. Only a run that meets every gate registers the model, as a new version of `trip_time_model` (v0, v1, ...). A blocked run shows as failed, with its metrics but no model. Tests always run with W&B off.

### Serve

```bash
uvicorn src.api:app --reload
```

Open http://127.0.0.1:8000/docs to try it. Quote the sample bookings from another terminal:

```bash
curl -s -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" --data @scripts/sample_request.json
```

- `POST /predict`: a list of bookings (`trip_id`, `tpep_pickup_datetime`, `passenger_count` or null, `PULocationID`, `DOLocationID`), up to 1,000 per request. Each booking gets a `predicted_duration_min`, in request order, with the `model_version` that answered.
- `GET /health`: 200 with the model version and the code's Git commit; 503 when no model is loaded.
- 422: a missing, extra or mistyped field (the Pydantic contract), or a value the data checks refuse, such as an unknown zone or an unreadable pickup time.
- No ML logic in the API: each booking is cleaned, validated and scored with the same functions and model as `python -m src.main`, so a live quote equals the batch quote of the same booking (tested).
- The API serves `models/model.joblib` by default. With `MODEL_SOURCE=wandb` in `.env`, it serves the W&B version that carries the alias `prod` instead (`WANDB_MODEL_ALIAS` changes the alias).
- Prediction logs: every quote is kept in memory with its booking, model version, correlation ID, time and latency. Once 20 are waiting (`api.log_batch_size` in `config.yaml`), they all go to W&B after the response, as the table `prediction_logs` in a run of job type `prediction-logs` (filter the project's runs by job type to see them). Stopping the API tries to send whatever is still waiting; on Render the container can stop before that upload finishes, so those last rows can be lost (it happened to the deploy smoke tests' quotes). Refused requests (422) log nothing.
- Logging never blocks or breaks a quote: without `WANDB_API_KEY`, or with W&B unreachable, the batch is dropped with a warning in the log. With `WANDB_MODE=disabled`, nothing is sent. A crash loses the rows still waiting: this is monitoring, not an audit record.

### Run in Docker

The image holds the API, `config.yaml`, the zone table and one model, nothing else. Build it after `dvc pull` and `dvc repro` (it copies `models/model.joblib`):

```bash
docker build -t ridequote-api .
docker run --rm -p 8000:8000 ridequote-api
```

Then call it with the same `curl` as above, or open http://127.0.0.1:8000/docs.

- Packages come from `conda-lock.yml`, pruned to what serving imports (Python, pandas, NumPy, scikit-learn, joblib, PyYAML, python-dotenv, W&B, FastAPI, Pydantic, Uvicorn); pytest, DVC and the notebook tools stay out.
- `.dockerignore` is an allow-list: only the files the API reads reach the build. No trip data, tests, notebooks, logs, workflows or `.env`. The one data file is the zone table (`data/reference/taxi_zones.csv`, 265 zones, 20 KB): every quote needs it for the zone distance, boroughs and airport flags.
- The build fails if the API cannot import or the model cannot load in the image.
- Runs as a regular user. Docker marks the container healthy only while `/health` answers 200 (`docker ps`).
- Listens on `PORT` (8000 unless set; Render sets it). Release builds add `--build-arg MODEL_VERSION=trip_time_model:vN --build-arg GIT_COMMIT=<sha>`, which `/health` reports.
- No secrets are baked in: to send prediction logs to W&B, pass your key at run time with `docker run --rm --env-file .env -p 8000:8000 ridequote-api`. Without it, the API still quotes and logs a warning per batch.

### Test

```bash
pytest --cov=src --cov-branch
flake8 --isolated --max-line-length=120 --extend-ignore=E203 src tests
```

### Continuous integration

`.github/workflows/ci.yml` runs on every pull request to `dev` or `main` and on every push to `main`. `dev` and `main` accept a merge only when both checks pass:

- `lint`: the flake8 command above, then `detect-secrets scan` (1.5.0, the grader's scanner) on every tracked file, in seconds. Any finding fails the job and names the file and line, never the value. `conda-lock.yml` (package checksums) and the `.dvc` pointers (data md5s) are skipped: their hashes are public.
- `test-and-build`: rebuilds the environment from `conda-lock.yml`, pulls the data with DVC, stops if `dvc.lock` no longer matches the code, settings or data (run `dvc repro` and commit `dvc.lock`), runs `dvc repro` with W&B off (every quality gate), runs the tests with at least 90 % branch coverage, and builds the Docker image.

Each run's Summary shows the gate results; its artifact keeps `logs/pipeline.log`, `reports/predictions.csv`, `coverage.xml` and `dvc.lock` for 30 days. The model CI trains is only evidence that the pipeline still reproduces: it is never uploaded or deployed. CI reads the data with a DagsHub token, set once per repository:

```bash
gh secret set DAGSHUB_TOKEN
gh variable set DAGSHUB_USER --body samuelelizondor
```

CI's `dvc repro` reproduces the quotes (`reports/predictions.csv`) and every gate number exactly. `clean.csv` and `model.joblib` differ from the laptop's by a few bytes: Linux and macOS compute the zone distance (`np.hypot`) with a last-digit difference for about 15% of zone pairs, and the boosting sums in a different order. The stale-`dvc.lock` check compares inputs (code, settings, data), so it is not affected.

### Release and deploy

A person decides **what** ships (moves the W&B alias `prod` to a gated model version) and **when** (publishes a GitHub release from `main`). Publishing starts `.github/workflows/deploy.yml` ("CD - Deploy to Render"):

1. `guard` (`release-guard.yml`): the release tag must be on `main`, so only reviewed, checked code ships.
2. `ci`: the full CI again, on the tagged commit.
3. `publish-image`: DVC pulls the zone table the image needs (`data/reference/taxi_zones.csv`, on DagsHub, not in Git; the training data is never pulled), `scripts/fetch_prod_model.py` downloads the version `prod` points to (for example `trip_time_model:v1`; never the model CI trained), the image is built with it, labelled with the model version and commit, smoke-tested as a container (`scripts/smoke_test.py`: `/health` on the release commit and model, three quotes), and only then pushed to GHCR as `1.0.1`, `1.0`, `latest` and `sha-abc1234`.
4. `deploy`: Render's deploy hook runs that exact image; the smoke test then waits (up to 20 minutes: free services sleep) until the live `/health` reports the release commit and model, and quotes the sample bookings.

**One-time setup**

1. Secrets and variables, besides CI's (`DAGSHUB_TOKEN` and `DAGSHUB_USER`, which the release also uses for the zone table): `gh secret set WANDB_API_KEY`, `gh variable set WANDB_ENTITY --body samuelelizondor-mlops`.
2. Publish the first release (below). Its `deploy` job stops at "Check required deploy settings": expected, the Render service does not exist yet. The image is already on GHCR.
3. Make the package public: GitHub profile > Packages > `ridequote-trip-time` > Package settings > Change visibility > Public (Render then pulls it without a password).
4. Render > New > Web Service > Existing Image: `ghcr.io/samuelelizondor/ridequote-trip-time:1.0.1`, Free plan, Health Check Path `/health`, environment variables `WANDB_API_KEY` and `WANDB_ENTITY` (only for the prediction logs: the model is already inside the image). Turn Auto-Deploy off if offered and copy the Deploy Hook URL (it works like a password).
5. `gh secret set RENDER_DEPLOY_HOOK_URL` (paste the hook) and `gh variable set RENDER_SERVICE_URL --body https://<service>.onrender.com`, then rerun the release's failed jobs: `deploy` goes green.

**How to release**

1. Merge `dev` into `main` through a pull request (both checks green), and wait for the CI run on `main`.
2. In W&B > Artifacts > `trip_time_model`, move the alias `prod` to the gated version to ship, after comparing its validation metrics with the live one's.
3. Add a row to the [Changelog](#changelog) (on `dev`, before step 1).
4. GitHub > Releases > Draft a new release > new tag `vX.Y.Z` on `main` > Publish release. A draft or a bare tag starts nothing; published tags are never moved or reused.
5. Watch Actions > "CD - Deploy to Render". When it is green, `/health` shows the new `git_commit` and `model_version`.

**Rollback**: Actions > "CD - Deploy to Render" > Run workflow > branch `main`, tag of the release to go back to (for example `v1.0.1`). `guard`, `ci` and `publish-image` are skipped: Render redeploys the existing image `ghcr.io/samuelelizondor/ridequote-trip-time:1.0.1`, so code and model go back together and nothing is rebuilt, then the live smoke test runs. Afterwards move `prod` back to the version that release serves (its `/health` shows it), so the next release does not ship the rolled-back model again. To roll forward, run the workflow again with the newer tag.

Rollback log (rehearsals and real rollbacks, newest first):

| Date | From | Back to | Why |
| --- | --- | --- | --- |
| 2026-12-03 | `v1.1.0` (`trip_time_model:v0`) | `v1.0.1` (`trip_time_model:v1`) | Rehearsal. [Run 47045565635](https://github.com/samuelelizondor/ridequote-trip-time/actions/runs/47045565635): only `deploy` ran, Render redeployed the image `1.0.1` and the live smoke test passed in about a minute; `/health` showed `trip_time_model:v1` and commit `e4ea1b8`, and `prod` moved back to v1. Rolled forward with tag `v1.1.0` ([run 47046007933](https://github.com/samuelelizondor/ridequote-trip-time/actions/runs/47046007933)) and `prod` returned to v0 |

To see a batch of prediction logs right away, send 20 bookings in one request: `curl -s -X POST https://ridequote-trip-time.onrender.com/predict -H "Content-Type: application/json" --data @scripts/monitoring_request.json`. Copy the response's `x-correlation-id` header (add `-i` to see it), then find it in W&B (job type `prediction-logs`, table `prediction_logs`) and in Render > Logs.

### Model card

| Item | Value |
| --- | --- |
| Model | `HistGradientBoostingRegressor` with quantile loss at 0.58 (aimed slightly above the median, because short quotes make riders late), 300 iterations, learning rate 0.1, saved with its preprocessing as one scikit-learn Pipeline |
| Target and output | `duration_min`, drop-off time minus pickup time; the API returns `predicted_duration_min`, in minutes, rounded to one decimal |
| Inputs | Known at booking only: pickup and drop-off zone, requested pickup time, passenger count. Derived: straight-line zone distance, hour, weekday, weekend, boroughs, airport and same-zone flags, and typical trip times per zone, zone pair and time band (target-encoded in 5 folds, training rows only) |
| Intended use | The trip-time estimate on the booking screen, for information only: it sets no price or dispatch order |
| Training data | NYC TLC yellow taxi, January 2024: 200,000 sampled trips, 193,136 after cleaning, split by time 70/15/15 (135,194 train, 28,971 validation, 28,971 test); versioned with DVC on DagsHub |
| Metric and gates | `mae` <= 4.10 min, `on_time_share` (within ±3 min) >= 57.7%, `big_miss_share` (over 10 min off) <= 9.0%, `bias` -1.0 to +2.0 min, test mae <= 1.05 x validation mae ([Goal and success metrics](#goal-and-success-metrics)) |
| Gate result, validation | mae 3.55 min, on-time 58.6%, big misses 5.4%, bias -0.86: every gate met |
| Gate result, test | mae 3.42 min, on-time 60.0%, big misses 4.9%, bias -0.76; test/validation mae 0.96: met |
| Final check, March 2024 | mae 3.79 min, on-time 57.6%, big misses 6.7%, bias -1.13: `bias` and `on_time_share` not met (quotes drift short a month later) |
| Limits | Public TLC trips stand in for RideQuote's own; one winter month of training data; quotes drift short over time; weaker in outer boroughs (Queens bias -2.2); bookings in unknown zones get a quote with the distance filled in from training data; no retraining or drift monitoring yet ([Open gaps](#open-gaps)) |
| Version served | `trip_time_model:v0`, aliased `prod` in W&B, live since release 1.1.0. A release image holds the version `prod` pointed to when it was built; `/health` reports it |
| Lineage | v0 was trained at commit `8ec187a` on raw data md5 `1e8565fc66e4aca1a8379cbfcf37c742` (the `.dvc` pointer's); its file md5 `c88b14afc2af5572348390485384e7ec` is the model's in `dvc.lock` |

### Changelog

Application releases (Git tag, image tag) and model versions (W&B) are numbered separately: the table links them.

| Release | Date | Model (W&B) | W&B run | Validation (mae, on-time, big misses, bias) | Change |
| --- | --- | --- | --- | --- | --- |
| 1.0.0 | 2026-12-03 | `trip_time_model:v1` | `01-hgb-mean-baseline` | 3.58 min, 58.3%, 5.5%, -0.93 | Not deployed: the image build stopped because the zone table (DVC-tracked, not in Git) was missing from the release checkout. No image exists for 1.0.0 |
| 1.0.1 | 2026-12-03 | `trip_time_model:v1` | `01-hgb-mean-baseline` | 3.58 min, 58.3%, 5.5%, -0.93 | First deployed release: the plain-mean baseline (`loss: squared_error`); the release job now pulls the zone table from DagsHub before building the image |
| 1.1.0 | 2026-12-03 | `trip_time_model:v0` | `02-hgb-quantile-0.58-candidate` | 3.55 min, 58.6%, 5.4%, -0.86 | The quantile 0.58 candidate (`loss: quantile`), better than 1.0.1 on all four validation metrics. The file is identical to `v0`, first registered by an earlier run (`pious-pine-1`): W&B reuses a version when the content is the same, so there is no `v2`, and `v0`'s metadata now names this run's commit |

### Structure

```text
.
├── .github/workflows/
│   ├── ci.yml               # every PR: lint, dvc.lock, pipeline, tests, image
│   ├── deploy.yml           # release: guard, CI, image, Render; rollback by tag
│   └── release-guard.yml    # a release tag must be on main
├── config.yaml              # every setting: paths, cleaning, features, gates
├── .env.example             # W&B secret and switch names (copy to .env)
├── .dvc/config.local.example  # DagsHub login template (copy to config.local)
├── environment.yml          # readable package list, source of the lock file
├── conda-lock.yml           # exact packages per platform: laptop, CI, Docker
├── Dockerfile               # API image: locked packages, serving code, model
├── .dockerignore            # allow-list of the files the image may contain
├── dvc.yaml / dvc.lock      # the pipeline as one DVC stage, md5 of each file
├── data/                    # .dvc pointers in Git, CSVs on DagsHub (dvc pull)
│   ├── raw/                 # January 2024 trips: train, validation, test
│   ├── reference/           # taxi zone table (the API reads it too)
│   ├── inference/           # February 2024 bookings, quoted as new ones
│   ├── final_check/         # March 2024 trips, scored once
│   └── processed/           # cleaned trips (generated)
├── src/
│   ├── main.py              # orchestrator: python -m src.main
│   ├── config.py            # loads config.yaml
│   ├── logger.py            # terminal and log file, one format
│   ├── load_data.py         # reads the raw trips
│   ├── clean_data.py        # cleaning rules, booking-time inputs
│   ├── validate.py          # data checks: bad data stops the run
│   ├── contract.py          # booking inputs and quote floor (pipeline and API)
│   ├── features.py          # unfitted preprocessing recipe
│   ├── train.py             # fits recipe and model (the only fit)
│   ├── evaluate.py          # metrics for the quality gates
│   ├── infer.py             # quotes new bookings
│   ├── utils.py             # CSV and model read/write helpers
│   ├── tracking.py          # W&B: runs, model registry, prediction logs
│   ├── registry.py          # downloads the model version aliased prod
│   └── api.py               # FastAPI: GET /health, POST /predict
├── scripts/
│   ├── fetch_prod_model.py  # release: prod -> one version -> model.joblib
│   ├── smoke_test.py        # checks a running API: health, commit, quotes
│   ├── sample_request.json  # 3 bookings (the smoke test sends them)
│   └── monitoring_request.json  # 20 bookings: one batch of prediction logs
├── notebooks/               # final_check_2024_03.ipynb (March, scored once)
├── tests/                   # one file per module, plus pipeline, image,
│                            # workflow and release-script rules; W&B off
└── TEAM_BRIEF.md            # team decisions and contracts
```

Generated and ignored by Git: the CSVs under `data/`, `models/model.joblib`, `reports/predictions.csv`, `logs/` and `wandb/`. The pipeline creates `data/processed/`, `models/`, `reports/` and `logs/` when it runs.

### Owners

This project was developed collaboratively by the team. Each team member owned the implementation and testing of their assigned modules, integrated their work into the repository, ran the relevant tests, opened the corresponding pull request, and acted as the point of contact for their module. Every pull request was reviewed by another team member.

**Repository administrator:** Samuel Elizondo Ramírez (@samuelelizondor)

- **Samuel Elizondo Ramírez (@samuelelizondor):** team setup, `config.py`, `main.py`, and pipeline test
- **Aryo Wicaksono (@aryoar):** `utils.py`, `load_data.py`
- **Jeevan Sreekumar (@jeevansree):** `clean_data.py`
- **Rebeca Soriano Abejón (@rebecasorianoo):** `validate.py`
- **Marc Mansour (@MarcMansour02):** `features.py`, `train.py`
- **Rafael Sastre Perelló (@rsastreper):** `evaluate.py`, `infer.py`