# Team brief

## Business and target
Business case: README.md, section 1 (committed to dev on 10 Nov 2026)
Use case: the rider decides whether to book now and when to leave, using the predicted trip time in minutes (README, Solution)
Notebook: notebooks/nyc_taxi_eta.ipynb
Target: duration_min | Problem type: regression | ID column: trip_id | Time column: tpep_pickup_datetime (sort and split only, not a feature)

## Features, model, metric and split
Feature groups: numeric: straight_km, pickup_hour, pickup_weekday, is_weekend, passenger_count, same_zone, pu_airport, do_airport -> median impute + scale (passenger_count 4.7% missing; unknown zones have no distance)
Feature groups: categorical: pu_borough, do_borough -> most-frequent impute + one-hot, ignore unknown (few values)
Feature groups: target_encoded: PULocationID, DOLocationID, zone_pair, pair_band, pu_band, do_band -> TargetEncoder (continuous, KFold 5, shuffle, random_state 42) + scale (too many values for one-hot)
Excluded columns: tpep_dropoff_datetime, trip_distance, fare_amount, extra, mta_tax, tip_amount, tolls_amount, improvement_surcharge, total_amount, congestion_surcharge, Airport_fee, cbd_congestion_fee, payment_type (post-trip); VendorID, RatecodeID (unknown at booking); store_and_fwd_flag (not useful); trip_id, tpep_pickup_datetime (ID and time)
Model: HistGradientBoostingRegressor via model_params {"model_type": "hist_gradient_boosting", "loss": "quantile", "quantile": 0.58, "max_iter": 300, "learning_rate": 0.1} (passes every gate, highest on_time_share on validation)
Metric: keys "mae", "rmse", "r2", "bias", "on_time_share", "big_miss_share"; bias = mean(prediction - actual) in min, negative = quotes too short; on_time_share = share with |error| <= 3 min; big_miss_share = share with |error| > 10 min; shares are fractions (0.577 = 57.7%); 3 and 10 in SETTINGS["business"]; gates on validation: mae <= 4.10, on_time_share >= 0.577, big_miss_share <= 0.090, bias between -1.0 and 2.0 (README, Goal); test gate: test mae <= 1.05 x validation mae, reported only, never used to choose
Split: time-ordered (sort by tpep_pickup_datetime, shuffle=False); test 0.15 and validation 0.15, both of the full dataset; random_state 42

## Rules, contract and decisions
Validation rules: zone IDs within 1-265 (app and zone map out of sync); no negative passenger_count or straight_km (broken export); target within 1-180 min (labels already cleaned); no column outside the data contract (personal data slipping in) (README Risks, notebook §6)
README follow-ups: amend Solution and Risks: unknown zones are quoted by the model with imputed distance, lookup fallback is production plan -> done (10 Nov 2026); confirm ±3 min, bias range and 10% rule (non-blocking) -> product owner
features.py signature: get_feature_preprocessor(numeric_columns, categorical_columns, target_encoded_columns, random_state=42, target_encoder_folds=5); SETTINGS["features"] keys: numeric, categorical, target_encoded
Agreed extra parameters: clean_dataframe(zone_table=None, rules=None), both required, ValueError if missing, rules = SETTINGS["cleaning"]; validate_dataframe(non_negative_columns=None, valid_zone_range=None, target_range=None, allowed_columns=None, zone_columns=None); split_data(shuffle=True), main passes False; evaluate_model(on_time_minutes=3, big_miss_minutes=10)
utils.py helpers: load_csv, save_csv, save_model, load_model
Environment: scikit-learn >= 1.9 (KFold as TargetEncoder cv; saved model tied to this version), pytest-cov, black, radon, pylint, matplotlib, pyarrow, ipykernel (notebook libraries in the shared file, solo and team repo: all imports declared)
Decisions: gates in SETTINGS until Session 10 -> accept README's config.yaml wording (course rule); final model params fixed in SETTINGS, candidate comparison stays in notebook (reviewable release); sort by pickup time before split_data (time-ordered split); zone table data/reference/taxi_zones.csv loaded with utils.load_csv, fail fast if missing (needed in training and inference)
Decisions: cleaning, both modes: drop post-trip and not-at-booking columns; derive with the zone table pickup_hour, pickup_weekday, is_weekend, pu/do_borough ("Unknown" if not in table), pu/do_airport (zones 1, 132, 138), straight_km (centroid distance, missing for unknown zones), same_zone, zone_pair, pair_band, pu_band, do_band (0-5 night, 6-9 morning, 10-15 midday, 16-19 evening, 20-23 late, plus wd/we)
Decisions: cleaning, training mode only: duration_min = dropoff - pickup in min; drop rows under 1 or over 180 min, zone 264 or 265, meter distance 0, or meter speed over 100 km/h; inference mode never drops a row
Decisions: style: black, then flake8; .flake8 equals the grader (flake8 --isolated --max-line-length=120 --extend-ignore=E203 src tests); .vscode/settings.json never committed
Decisions: config: no column names, paths or parameters as literals in src/; SETTINGS["cleaning"] holds flat role -> name blocks (columns: raw TLC; zone_columns; derived_columns, names match SETTINGS["features"]; role keys differ from column names) plus unknown_borough, day_types, miles_to_km, datetime_format "%Y-%m-%d %H:%M:%S"
Decisions: quality: radon complexity <= 10 per function; src/ lines <= 100 (pylint default); TODO print lines accepted until logging replaces prints (Session 10)
Decisions: validate: zone_columns is a plain list; main.py fills zone_columns from SETTINGS["cleaning"]["columns"] (pickup_zone, dropoff_zone) and target_range from cleaning's min/max_minutes, so each value is defined once; main.py always passes allowed_columns (training and inference); a rule naming a missing column raises
Decisions: features: estimator settings (median, most_frequent, handle_unknown="ignore", target_type continuous, dense one-hot) stay in features.py as the recipe; random_state and target_encoder_folds come from SETTINGS; a non-list, empty or overlapping column group raises
Decisions: train: 4 estimators (regression: ridge, hist_gradient_boosting; classification: logistic_regression, hist_gradient_boosting); model_type falls back to hist_gradient_boosting so model_params=None works; recipe cloned, model_params copied; contract signature kept (X_train, 6 parameters): pylint C0103/R0913/R0917 accepted
Decisions: evaluate: error = prediction - actual (negative bias = quotes too short); on_time_share uses |error| <= on_time_minutes, big_miss_share uses |error| > big_miss_minutes; classification returns only threshold-free roc_auc and pr_auc; every value a plain float; contract signature kept (X_eval, 6 parameters): pylint C0103/R0913/R0917 accepted
Owners (solo): all modules -> Samuel