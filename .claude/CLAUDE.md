# denmark_weather_arena

> Weather-driven ML **arena**: a REAL, keyless Denmark weather API paired with a
> SYNTHETIC target whose true generating function is **planted and known**. The repo
> exists to prove, with numbers, that a weather-driven backtest on *observed* weather is
> a temporal leak — and that swapping in the real day-ahead *forecast* roughly triples
> the error, almost none of it the model's fault.

Educational "101" portfolio project (Dima806). Full spec: `.llm/PRD_denmark_weather_arena.md`.
Companion article: *"Weather ML 101: Your Model Is Fine, the Forecast Is the Problem."*

---

## 1. The thesis — read this first

The whole repo is one argument. Every module, notebook, and test serves it. When a
decision is unclear, pick whatever keeps this demonstration honest and legible.

1. **Weather-driven ML** = `target = f(weather)` (wind power, demand, footfall, orders…).
   The standard recipe — collect historical weather + target, fit, backtest — gives a
   gorgeous backtest because weather is a strong, clean signal.
2. That backtest is a **temporal leak**. It feeds the model the weather that *actually
   occurred*. In production that weather does not exist yet: you have a **forecast**,
   which is wrong, and more wrong the further out you look.
3. Re-evaluate the **same trained model** on the real **day-ahead forecast** for the
   *same* target hours and the error roughly **triples**. The extra error is the
   *forecast's*, and no amount of model tuning reduces it.
4. Because the target's truth (a turbine **power curve**) is **planted**, the error
   decomposes **exactly**:
   - evaluate the one model on **observed** weather → error is the *model's* own
     (irreducible noise + estimation);
   - evaluate it on **forecast** weather → error is *model + forecast*;
   - the gap is **100% the forecast's share**. Hold weather at truth ⇒ near-perfect;
     swap in the forecast ⇒ the error appears.
5. Upshot the reader should leave with: **evaluate on forecasts, never on observed
   weather**; stop over-tuning the model once it's the small term; **ship ranges, not
   points** (a forecast is a distribution) and score them with **CRPS**; report **skill
   scores** vs persistence and climatology, not raw RMSE.

Flagship example: **wind-power generation in Denmark** (≈half of Danish electricity).
Secondary planted example: weather → **electricity demand** (degree-days + daylight).

---

## 2. Project status

**Built.** The full `src/` layout, six notebooks (01→06, all < 4 min on cache), the
Streamlit app, offline tests + fixtures, and docs are in place. `make ci` passes offline
(28 passed, 3 DK_LIVE-skipped). 16 figures in `outputs/figures/`, 12 JSONs in
`outputs/data/`. The sections below are both the design spec and the as-built shape — keep
them in step; update the PRD first if the design needs to change.

As-built invariants that encode the thesis (keep these true):
- **Forecast-error model is UNBIASED additive** (`forecast.py::make_forecast`): observed +
  AR(1) error whose std grows with lead time and saturates at the climatological spread.
  Do **not** reintroduce a shrink-toward-climatology model — it makes the scatter look
  biased and muddies the decomposition.
- The decomposition is evaluated **against the planted truth** (power curve on observed
  wind), so the identity closes to ~1e-17. Flagship Horns Rev @ 24 h: observed RMSE ≈ 0.063,
  forecast RMSE ≈ 0.19, ratio ≈ **3.1×**; ratio runs 3–5.5× across sites. Recovery RMSE
  ≈ 0.069 (< 0.08 asserted). Horizon rises to a ~5× plateau near climatology RMSE ≈ 0.37.

---

## 3. Commands (Makefile)

```
make setup       # first-time: install uv, uv sync --all-extras, register ipykernel
make sync        # uv sync --all-extras
make lint        # format + check + typecheck (run before every commit)
make format      # ruff format src/ tests/ app/
make check       # ruff check --fix src/ tests/ app/
make typecheck   # ty check src/
make test        # pytest — OFFLINE ONLY, no network (fixtures + FakeAPI)
make test-cov    # pytest with coverage
make test-live   # DK_LIVE=1 pytest tests/test_live.py — real keyless API, needs internet
make notebooks   # execute all notebooks against CACHED data (240s timeout each)
make run         # streamlit run app/streamlit_app.py
make lab         # jupyterlab
make ci          # sync + lint + test  (what CI runs — offline)
make dev         # lint + test  (fast local loop)
```

Package manager is **uv** (never pip/conda/poetry directly). Run project code as
`uv run <cmd>`.

---

## 4. Architecture

```
src/
  config.py              pydantic-settings; loads config/settings.yaml (places, curve params,
                         horizons, seeds, cache paths). All tunables live in settings.yaml.
  weather/               THE REAL, KEYLESS DATA LAYER (built like the kz_weather.py sample)
    client.py            stdlib-only multi-provider client (Open-Meteo default, Visual Crossing 2nd)
    places.py            5 regions + major cities + offshore wind farms; DK/EN aliases; geocoding
    archive.py           historical OBSERVED weather (ERA5 archive) — training + ground truth
    forecast.py          live forecast (≤16 d) AND archived PAST forecasts (needed for decomposition)
    cache.py             cache every response to parquet (reproducible notebooks; offline CI)
  synthetic/             REAL weather in, KNOWN-TRUTH target out
    power_curve.py       PLANTED turbine curve: 0 below cut-in, ∝ wind³ to rated, flat to cut-out, 0 above
    demand.py            PLANTED demand model (heating/cooling degree-days + daylight)
    generate.py          real weather -> target + realistic noise + occasional outages (seeded)
  models/
    baselines.py         persistence (tomorrow = today) + climatology (seasonal avg) — skill denominators
    linear.py            linear / spline features
    trees.py             gradient boosting
    xgb.py               XGBoost — house default
    recover.py           measure how well a model recovers the PLANTED power curve
  evaluation/
    decompose.py         observed-weather error vs forecast-weather error — THE SHOWPIECE
    horizon.py           error vs forecast lead time (1 h … 16 d)
    metrics.py           RMSE, MAE, CRPS, skill score vs baseline
    comparison.py        arena harness
  visualisation.py       time series, power curve, decomposition, Denmark region map

notebooks/  01_the_weather_client → 02_synthetic_power_from_real_wind →
            03_models_that_recover_the_truth → 04_the_forecast_is_the_problem (showpiece) →
            05_horizon_features_and_regions → 06_what_to_actually_do
app/streamlit_app.py     live weather · power-curve lab · model-vs-truth · observed-vs-forecast
tests/      offline unit tests + fixtures; one DK_LIVE-gated live suite
config/settings.yaml     single source of truth for places, curve params, horizons, seeds, cache paths
data/fixtures/           small cached API responses for offline tests + notebooks
outputs/figures/         generated figures for the article
```

### The three weather endpoints (why the arena is possible)
1. **Observed history** — ERA5 archive, decades of real hourly weather (keyless). Training +
   ground-truth evaluation.
2. **Live forecast** — up to 16 days ahead (keyless). Deployment path.
3. **Archived past forecasts** — *what was actually forecast for a past day*. This is the
   piece that makes the decomposition possible: compare, for the **same hours**, the weather
   that was predicted against the weather that occurred. Do not drop or stub this out.

---

## 5. Domain glossary — use these terms precisely

- **Planted truth** — the target's true generating function is written by us (the power
  curve / demand model), so "how well did the model recover the truth" is measurable, and
  the error split is exact rather than hand-waved. The target is synthetic *by design*;
  the covariates (wind, temp, cloud, radiation, pressure) are **real** Danish weather.
- **Power curve** — turbine physics: `P = 0` below cut-in; `P ∝ wind³` between cut-in and
  rated; `P = rated capacity` (flat) between rated and cut-out; `P = 0` above cut-out.
  Parameters live in `config/settings.yaml`.
- **Temporal leak** — evaluating on observed weather uses information unavailable at
  prediction time. Name it this, plainly, in notebook 04.
- **The decomposition** — one trained model, two evaluations on the same target hours:
  observed-weather error (= model's share) vs forecast-weather error (= model + forecast).
  The gap is the forecast's share and it dwarfs the model's.
- **Skill score** — report results relative to a baseline, e.g. `1 − error_model /
  error_baseline`. Baselines are **persistence** and **climatology**. Never headline a raw
  RMSE without its skill score.
- **CRPS** — proper scoring rule for probabilistic forecasts. A weather forecast is a
  distribution; the responsible prediction is a range, scored with CRPS, not a point.
- **Horizon** — forecast lead time. Error grows with horizon toward climatology; 1 h ahead
  is easy, ~10 days ahead is nearly climatology.

---

## 6. Hard constraints — non-negotiable

### Data, licensing, attribution
- **Keyless only.** No API keys, no registration, no `.env` secrets, no scraping, no
  robots-txt bypass. If you add a provider it must be keyless and fair-use. Providers:
  **Open-Meteo** (default) and **Visual Crossing** (secondary); optional **Energinet** open
  data to sanity-check the synthetic curve against real aggregate DK wind generation.
- **Attribution is required and must appear wherever data is shown** — notebooks, the app,
  and every saved figure. Open-Meteo is **CC BY 4.0, non-commercial**; state that plainly
  (Visual Crossing is the commercial-friendly fallback, with its credit line).
- **Cache everything to parquet.** Never hammer the API; a repeat request must be served
  from cache (asserted in `tests/test_cache.py`).

### Reproducibility
- Seed the synthetic target and all splits (seeds in `config/settings.yaml`).
- Curve recovery and the observed-vs-forecast decomposition are **asserted against the
  planted truth** in tests — they are correctness checks, not just demos.

### Compute budget (2-CPU / 8 GB Codespace, no GPU)
- Hourly data, a handful of sites, a few years. Everything trains in seconds to a couple of
  minutes on 2 cores. No GPU, no distributed anything.
- **Each notebook must run in < 4 minutes against cached data.**

---

## 7. Testing strategy

- **`make test` is fully offline** and must stay that way. CI never touches the network.
- Unit tests use a **fake transport (`FakeAPI`) + parquet fixtures** in `data/fixtures/`
  (the kz_weather.py sample's pattern). Add a fixture rather than reaching for the network.
- The only networked tests are in **`tests/test_live.py`, gated behind `DK_LIVE=1`**; they
  assert real current/forecast/archive data lands in sane ranges.
- Keep the asserted guarantees intact when refactoring: places/aliases resolve offline
  (`test_places`), both providers parse offline (`test_client_offline`), cache round-trips
  and is reused (`test_cache`), the planted curve is correct (`test_power_curve`), a model
  recovers it (`test_recover`), and the decomposition sums with forecast > observed
  (`test_decompose`).

---

## 8. Code conventions

- **The weather-fetch core of `src/weather/` is STANDARD-LIBRARY ONLY and 3.8+ compatible**
  (`urllib.request`, `json`, …), mirroring the kz_weather.py sample. Do **not** pull
  `requests`/`httpx`/`numpy`/`pandas` into the client or transport. The only third-party
  touch in the data layer is **parquet caching (pyarrow)** in `cache.py`; conversion to
  pandas happens at the edges, above the client.
- **Everything else is Python 3.11+** and may use the full stack: `numpy`, `scipy`,
  `pandas`, `pyarrow`, `scikit-learn`, `xgboost`, `matplotlib`, `plotly`, `streamlit`,
  `pydantic`/`pydantic-settings`, `pyyaml`. Optional extras: `folium`+`streamlit-folium`
  (DK map), `shap` (feature effects). All free / open-source / CPU.
- **Lint & types must be clean** before commit: `ruff` (line-length 99, E501 ignored, rules
  `E,F,W,I,UP,N,B,A,SIM,PTH` — note `PTH`: prefer `pathlib` over `os.path`) and **`ty`**
  (Astral's type checker) on `src/`. Just run `make lint`.
- **Config, not constants.** Places, curve params, horizons, seeds, and cache paths come
  from `config/settings.yaml` via `src/config.py` (pydantic-settings). Don't hard-code them.
- XGBoost is the **house default** model; always show it beating persistence + climatology.

---

## 9. Streamlit app (`app/streamlit_app.py`)

Four panels, matching the arena: (1) **live Denmark weather** — pick a region/city/offshore
site, pull current + forecast live, show on a Denmark region map with attribution;
(2) **power-curve lab** — set cut-in/rated/cut-out, watch real wind become synthetic
generation; (3) **model vs truth** — train and see curve recovery on observed weather;
(4) **observed vs forecast** — slide the horizon and watch the error decomposition move live.

---

## 10. Definition of done (PRD success criteria)

A feature is done when it holds up as an **asserted** test where the PRD says "asserted":
weather client resolves offline and lives sanely under `DK_LIVE=1`; cache serves repeat
requests; the planted curve is correct; a model recovers it within tolerance; the
decomposition sums with forecast error > observed error; models beat persistence +
climatology; the horizon curve rises toward climatology; CRPS + ranges are reported;
attribution shows everywhere; everything keyless/open-source/CPU; every notebook < 4 min on
cache; `make lint` and `make test` pass with zero errors offline.

---

## 11. Related projects & references

- Cross-links the article/notebook 06 + README make (verified to exist on github.com/Dima806
  — the PRD's `data_leakage_101` and `denmark_housing_prices` are NOT published, so link the
  real analogs instead): **train_test_leakage_demo** + **cv_arena** (the weather is the
  temporal leak), **prediction_intervals_arena** (forecasts are distributions → ranges),
  **calibration_arena** (honest uncertainty), **forecasting_arena** (forecasting done right),
  **marketing_mix_101** (weather as a driver), **timeseries_101** (temporal structure),
  **greater_london_apartment_price** (open-data, map-first Streamlit sibling). All Dima806;
  shared uv/Makefile/ruff/ty/pytest tooling.
- Key refs: Open-Meteo (Zippenfenig 2023), ERA5 (Hersbach et al. 2020), the turbine power
  curve (Manwell et al. 2009), CRPS (Gneiting & Raftery 2007), NWP skill limits (Bauer et
  al. 2015).

---

## 12. How to work in this repo

- **Caveman mode: ON** — terse, code-first replies; minimal prose; let the code and numbers
  talk. (The working-style skill lives at `.claude/skills/caveman.md`, which is
  git-ignored.) This file is detailed on purpose; your *replies* stay lean.
- `/compact` at notebook boundaries to keep context tight.
- Preserve the thesis (§1) above cleverness. If a change makes the forecast-vs-observed
  story harder to see or measure, it's the wrong change.
