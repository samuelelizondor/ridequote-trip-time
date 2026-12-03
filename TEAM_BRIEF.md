# Team brief

## Business and target

Business case: README.md, section 1
Use case: the rider decides whether to book now and when to leave, using the predicted trip time in minutes (README, Solution)
Notebook: `nyc_taxi_eta.ipynb` (exploration, kept outside the repo); `notebooks/final_check_2024_03.ipynb` (March 2024 final check, scored once)
Target: `duration_min` | Problem type: regression | ID column: `trip_id` | Time column: `tpep_pickup_datetime` (sort and split only, not a feature)

## Features, model, metric and split

Feature groups: numeric: `straight_km`, `pickup_hour`, `pickup_weekday`, `is_weekend`, `passenger_count`, `same_zone`, `pu_airport`, `do_airport` -> median impute + scale (`passenger_count` 4.7% missing; unknown zones have no distance)

Feature groups: categorical: `pu_borough`, `do_borough` -> most-frequent impute + one-hot, ignore unknown (few values)

Feature groups: target_encoded: `PULocationID`, `DOLocationID`, `zone_pair`, `pair_band`, `pu_band`, `do_band` -> TargetEncoder (continuous, KFold 5, shuffle, random_state 42) + scale (too many values for one-hot)

Excluded columns: `tpep_dropoff_datetime`, `trip_distance`, `fare_amount`, `extra`, `mta_tax`, `tip_amount`, `tolls_amount`, `improvement_surcharge`, `total_amount`, `congestion_surcharge`, `Airport_fee`, `cbd_congestion_fee`, `payment_type` (post-trip); `VendorID`, `RatecodeID` (unknown at booking); `store_and_fwd_flag` (not useful); `trip_id`, `tpep_pickup_datetime` (ID and time)

Model: `HistGradientBoostingRegressor` via `model_params` `{"model_type": "hist_gradient_boosting", "loss": "quantile", "quantile": 0.58, "max_iter": 300, "learning_rate": 0.1}` (passes every gate, highest `on_time_share` on validation)

Metric: keys `mae`, `rmse`, `r2`, `bias`, `on_time_share`, `big_miss_share`; bias = mean(prediction - actual) in min, negative = quotes too short; `on_time_share` = share with |error| <= 3 min; `big_miss_share` = share with |error| > 10 min; shares are fractions (0.577 = 57.7%); 3 and 10 in `config.yaml` business; gates on validation: `mae <= 4.10`, `on_time_share >= 0.577`, `big_miss_share <= 0.090`, bias between `-1.0` and `2.0` (README, Goal); test gate: test `mae <= 1.05 x validation mae`, blocks the release like the validation gates, never used to choose

Split: time-ordered (sort by `tpep_pickup_datetime`, `shuffle=False`); test 0.15 and validation 0.15, both of the full dataset; random_state 42

## Rules, contract and decisions

Validation rules: zone IDs within 1-265 (app and zone map out of sync); no negative `passenger_count` or `straight_km` (broken export); target within 1-180 min (labels already cleaned); no column outside the data contract (personal data slipping in); zone IDs, numeric features and the target hold numbers (source format changed); input that is not a DataFrame raises `TypeError`, every data rule raises `ValueError` (README Risks, notebook §6)

README follow-ups: confirm ±3 min, bias range and 10% rule (non-blocking) -> product owner

`features.py` signature: `get_feature_preprocessor(numeric_columns, categorical_columns, target_encoded_columns, random_state=42, target_encoder_folds=5)`

`config.yaml` features keys: `numeric`, `categorical`, `target_encoded`

Agreed extra parameters: `clean_dataframe(zone_table=None, rules=None)`, `main.py` always passes both; `None` falls back to `config.yaml` (`rules = cleaning` section, `zone_table = paths.zone_table`) per contract rule 5

`validate_dataframe(non_negative_columns=None, valid_zone_range=None, target_range=None, allowed_columns=None, zone_columns=None, numeric_columns=None)`

`split_data(shuffle=True)`, main passes `False`

`evaluate_model(on_time_minutes=3, big_miss_minutes=10)`

`run_inference(min_prediction=None)`

`utils.py` helpers: `load_csv`, `save_csv`, `save_model`, `load_model`

Environment: scikit-learn >= 1.9 (KFold as TargetEncoder cv; saved model tied to this version), pyyaml, pytest-cov, black, radon, pylint, matplotlib, pyarrow, ipykernel (all imports declared)

Decisions: final model params fixed in `config.yaml`, candidate comparison stays in the notebook (reviewable release); sort by pickup time before `split_data` (time-ordered split); zone table `data/reference/taxi_zones.csv` loaded with `utils.load_csv` (needed in training and inference)

Decisions: cleaning, both modes: drop post-trip and not-at-booking columns; derive with the zone table `pickup_hour`, `pickup_weekday`, `is_weekend`, `pu/do_borough` (`"Unknown"` if not in table), `pu/do_airport` (zones 1, 132, 138), `straight_km` (centroid distance, missing for unknown zones), `same_zone`, `zone_pair`, `pair_band`, `pu_band`, `do_band` (0-5 night, 6-9 morning, 10-15 midday, 16-19 evening, 20-23 late, plus wd/we)

Decisions: cleaning, training mode only: `duration_min = dropoff - pickup` in min; drop rows under 1 or over 180 min, zone 264 or 265, meter distance 0, or meter speed over 100 km/h; inference mode never drops a row

Decisions: style: black, then flake8; `.flake8` equals the grader (`flake8 --isolated --max-line-length=120 --extend-ignore=E203 src tests`); `.vscode/settings.json` never committed

Decisions: config: no column names, paths or parameters as literals in `src/`; `config.yaml` cleaning holds flat role -> name blocks (`columns: raw TLC; zone_columns; derived_columns`, names match features; role keys differ from column names) plus `unknown_borough`, `day_types`, `miles_to_km`, `datetime_format "%Y-%m-%d %H:%M:%S"`

Decisions: quality: radon complexity <= 10 per function; `src/` lines <= 100 (pylint default); no `# noqa` or other suppressions; 100% line and branch coverage

Decisions: validate: `zone_columns` is a plain list; `main.py` fills `zone_columns` from the cleaning columns (`pickup_zone`, `dropoff_zone`) and `target_range` from cleaning's `min/max_minutes`, so each value is defined once; `main.py` always passes `allowed_columns` (training and inference); `numeric_columns` is the `features.numeric` group plus both zone ID columns; a rule naming a missing column raises

Decisions: features: estimator settings (median, `most_frequent`, `handle_unknown="ignore"`, target_type continuous, dense one-hot) stay in `features.py` as the recipe; `random_state` and `target_encoder_folds` come from `config.yaml`; a non-list, empty or overlapping column group raises

Decisions: train: 4 estimators (regression: ridge, hist_gradient_boosting; classification: logistic_regression, hist_gradient_boosting); `model_type` falls back to hist_gradient_boosting so `model_params=None` works; recipe cloned, `model_params` copied; contract signature kept (`X_train`, 6 parameters): pylint C0103/R0913/R0917 accepted

Decisions: evaluate: error = prediction - actual (negative bias = quotes too short); `on_time_share` uses |error| <= `on_time_minutes`, `big_miss_share` uses |error| > `big_miss_minutes`; classification returns only threshold-free `roc_auc` and `pr_auc`; every value a plain float; contract signature kept (`X_eval`, 6 parameters): pylint C0103/R0913/R0917 accepted

Decisions: infer: `min_prediction=None` extra parameter, a floor for regression quotes; `main.py` passes the cleaning `min_minutes` only when `problem_type` is regression, and `run_inference` raises if a floor is used with a classifier; `main.py` renames prediction to `predicted_duration_min` and rounds for the report; `include_proba` with a model lacking `predict_proba` raises

Decisions: main: settings from `config.yaml`, paths resolved from `PROJECT_ROOT` at run time; recipe section holds `target_encoder_folds`; every gate logged as met / NOT met; any validation gate or the test gate not met raises `ReleaseBlockedError` before `save_model`: "Release blocked" logged, exit 1, no model and no quotes saved (processed data kept); bad data or config: logged, exit 1; real run reproduces README numbers

Decisions: logging: `logging.getLogger(__name__)` in every module, no print; `configure_logging()` in `src/logger.py`, called once by `main.py` (terminal + `logs/pipeline.log`, one format, level and path from `config.yaml`, replaces only its own handlers; the API will call it with the terminal only); lazy `%s` arguments, no f-strings in logger calls; WARNING for dropped training rows and each gate not met, ERROR for "Release blocked"; `main()` logs the exception and exits 1; `logs/` git-ignored

Decisions: config: every setting in `config.yaml`, read by `src/config.py` (`load_config`, `yaml.safe_load`; fails fast naming the file and missing sections); `CONFIG_PATH` in `src/config.py`; YAML values starting with `>=`, `<=` or `%` are quoted; README values checked against `config.yaml`

Decisions: final check: March 2024 scored once with the released model (`notebooks/final_check_2024_03.ipynb`, reuses `src/`); `mae` and `big_miss` met, bias `-1.13` and on_time `57.6%` not met; reported in README, nothing retuned

Decisions: clean_data fallback: a bare contract call reads rules and the zone table through `config.yaml`; `data/reference` stays git-ignored (`git ls-files data` check), so in a fresh clone the fallback stops with `FileNotFoundError` naming the path; the README says where to place the zone table

Decisions: data versioning: the four CSVs are tracked with DVC and stored on DagsHub (remote `dagshub`, token only in `.dvc/config.local`); `.gitignore` ignores data files (`data/**/*.csv`), never data folders, because DVC skips ignored folders; `dvc.yaml` is one stage, `python -m src.main`, with paths read from `config.yaml`; commit `dvc.lock` after every `dvc repro`

Decisions: tracking: W&B, all calls in `src/tracking.py`; every helper accepts `run=None` and does nothing, so tests (`tests/conftest.py` sets `WANDB_MODE=disabled`) and CI run without W&B; names in `config.yaml` `wandb` (project `ridequote-trip-time`, model `trip_time_model`), secrets in `.env` (`WANDB_API_KEY`, `WANDB_ENTITY`, `WANDB_MODE`, loaded by python-dotenv in `main()`, shell values win; `.env.example` committed with names only); online without a key stops the run before training; each run stores the config, the Git commit (`-dirty` when tracked files changed) and the raw-data md5 from its `.dvc` pointer, logs `val/`, `test/` and `gates/` (1 met, 0 not); the model is registered only after `Release approved` and `save_model`, with the lineage as metadata; a blocked or stopped run is closed with exit code 1 (failed in W&B); promoting a version to `prod` is a manual release step

Decisions: API: FastAPI in `src/api.py`, no ML logic: each booking goes through `clean_dataframe`, `validate_dataframe` and `run_inference` with the model `main.py` saved, and the inputs, checks and floor come from `src/contract.py` (shared with `main.py`), so live and batch quotes of the same booking are equal (tested); request fields match the bookings CSV (`trip_id`, `tpep_pickup_datetime`, `passenger_count` or null, `PULocationID`, `DOLocationID`), Pydantic `extra="forbid"` and `strict=True`, 1 to `api.max_bookings_per_request` bookings; 422 for a broken contract or refused data, 503 without a model, 500 for bugs; `/health` reports the model version (`MODEL_VERSION` in the image, `local` otherwise) and the Git commit (`GIT_COMMIT`, `RENDER_GIT_COMMIT` or `local`); model from `models/model.joblib` (`MODEL_SOURCE=local`, default) or from W&B by alias (`MODEL_SOURCE=wandb`, `WANDB_MODEL_ALIAS`, default `prod`) through `src/registry.py` (read only); one log line per request with an `X-Correlation-ID`; `run_inference` raises `TypeError` for a non-DataFrame or a model without `predict()`

Decisions: image: `conda-lock.yml` (generated from `environment.yml` for linux-64, linux-aarch64 and osx-arm64; regenerate and commit both together) is the only package source for the laptop, Docker and CI; `environment.yml` lists every package `src/` and `tests/` import (`fastapi` and `pydantic` included); pandas, NumPy, scikit-learn and joblib are pinned exactly because the model loads only with the versions it was trained with; the `Dockerfile` installs the lock in a miniforge builder, keeps only `RUNTIME_ROOTS` and their dependencies (122 of the 446 locked packages), and copies the env into `debian:12.12-slim`; `.dockerignore` is an allow-list (`**`, then `config.yaml`, `conda-lock.yml`, `api.py` and the `src` modules it imports, `features.py`, `models/model.joblib`, `data/reference/taxi_zones.csv`), checked by `tests/test_docker.py`; the build fails if `src.api` does not import or the model does not load; non-root user (uid 1000), `HEALTHCHECK` on `/health`, `uvicorn` on `${PORT:-8000}`; `MODEL_VERSION` and `GIT_COMMIT` build arguments label the release image

Decisions: prediction logs: every quote the API returns becomes one row (booking fields, `predicted_duration_min`, `model_version`, `correlation_id`, `logged_at` in UTC, `latency_ms`) kept in memory behind a lock; once `api.log_batch_size` (20) rows wait, the whole buffer goes to W&B after the response (FastAPI background task) through `tracking.log_prediction_batch`, as the table `wandb.prediction_table` in a run of job type `wandb.prediction_job_type` (`prediction-logs`) whose config holds the model version and Git commit; shutdown sends the rest; refused requests log nothing; logging never raises (off, no key or W&B unreachable: the batch is dropped with a warning or error in the log), so a crash or failed upload can lose waiting rows (monitoring, not an audit trail); `src/tracking.py` is therefore in the image, and the key reaches the container only at run time (`--env-file .env` locally, environment settings on Render)

Decisions: CI: `.github/workflows/ci.yml` on every pull request to `dev` or `main`, every push to `main`, by hand, and reused by the release workflow (`workflow_call`, with the release tag); job `lint` runs the grader's flake8 command (flake8 7.5.0, the locked version); job `test-and-build` installs `conda-lock.yml` with Miniforge 25.9.1-0 (conda-forge only, the Dockerfile's version), runs `dvc pull` with the DagsHub token (`DAGSHUB_TOKEN`, stored as a repository secret; the user name comes from the variable `DAGSHUB_USER`), fails when `dvc status` reports changed dependencies (a stale `dvc.lock`), runs `dvc repro` with `WANDB_MODE=disabled`, `pytest --cov=src --cov-branch --cov-fail-under=90` and `docker build`; the gate results go to the run summary and the log, predictions, coverage and `dvc.lock` to a 30-day artifact; the model CI trains is never uploaded or deployed; `dev` and `main` require both checks before a merge; `tests/conftest.py` creates `.pytest_cache` when missing, so the first `pytest` on a fresh clone passes

## Team authorship and module ownership

This project was developed collaboratively by the team. Each team member owned the implementation and testing of their assigned modules, integrated their work into the repository, ran the relevant tests, opened the corresponding pull request, and acted as the point of contact for their module. Every pull request was reviewed by another team member.

### Repository administrator

- Samuel Elizondo Ramírez (@samuelelizondor)

### Module owners

- `utils` -> Aryo Wicaksono (@aryoar), branch `feature/utils`
- `load_data` -> Aryo Wicaksono (@aryoar), branch `feature/load-data`
- `clean_data` -> Jeevan Sreekumar (@jeevansree), branch `feature/clean-data`
- `validate` -> Rebeca Soriano Abejón (@rebecasorianoo), branch `feature/validate`
- `features` -> Marc Mansour (@MarcMansour02), branch `feature/features`
- `train` -> Marc Mansour (@MarcMansour02), branch `feature/train`
- `evaluate` -> Rafael Sastre Perelló (@rsastreper), branch `feature/evaluate`
- `infer` -> Rafael Sastre Perelló (@rsastreper), branch `feature/infer`
- `config` and `main` -> Samuel Elizondo Ramírez (@samuelelizondor), branches `feature/team-setup`, `feature/main`

The team jointly agreed on the project architecture, contracts, validation rules, model-selection decisions, release gates, and production assumptions documented in this brief.
Decisions: release and deploy: a person moves the W&B alias `prod` (what ships) and publishes a GitHub release from `main` (when); `.github/workflows/deploy.yml` ("CD - Deploy to Render") then runs `guard` (`release-guard.yml`: the tag's commit must be on `main`), `ci` (`ci.yml` on the tag), `publish-image` (DVC pulls only the zone table the image copies, with the DagsHub token; `scripts/fetch_prod_model.py` resolves `prod` to one version through `src/registry.py` and writes it to `models/model.joblib`; the image is built with `MODEL_VERSION` and `GIT_COMMIT`, labelled with both, smoke-tested as a container by `scripts/smoke_test.py`, then pushed to GHCR as `X.Y.Z`, `X.Y`, `latest`, `sha-…`) and `deploy` (Render deploy hook with that image, then the live smoke test on the release commit and model); rollback is the same workflow run by hand with an older tag: only `deploy` runs, redeploying the old image (code and model together), then `prod` is moved back; Render runs the image with `WANDB_API_KEY` and `WANDB_ENTITY` only for prediction logs; `DAGSHUB_TOKEN`, `WANDB_API_KEY` and `RENDER_DEPLOY_HOOK_URL` are repository secrets, and `DAGSHUB_USER`, `WANDB_ENTITY` and `RENDER_SERVICE_URL` are variables; W&B runs are named in `config.yaml` (`wandb.run_name`, a number, the model and its role, with a `baseline` or `candidate` tag); release 1.0.1 ships the plain-mean baseline (`loss: squared_error`; 1.0.0 stopped at the image build: the zone table was not pulled), 1.1.0 the quantile 0.58 candidate if it beats it on validation; `.github/workflows` rules (job names branch protection requires, release order, rollback path, the release job's wandb version equal to the lock's) are checked by `tests/test_workflows.py`
