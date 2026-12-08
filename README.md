# denmark_weather_arena

> **Your model is fine. The forecast is the problem.**
>
> A weather-driven ML arena that pairs a **real, keyless** Denmark weather API with a
> **synthetic target whose true generating function is planted and known**. It proves, with
> numbers, that a weather-driven backtest on *observed* weather is a temporal leak — and that
> swapping in the real day-ahead *forecast* roughly **triples** the error, almost none of it
> the model's fault.

Educational "101" portfolio project. Companion article:
*"Weather ML 101: Your Model Is Fine, the Forecast Is the Problem."*
Everything is **keyless, open-source, and CPU-only** — it runs in a 2-core Codespace.

---

## The one argument

1. **Weather-driven ML** means `target = f(weather)` — wind power, electricity demand, footfall,
   delivery orders. The flagship here is **Danish wind-power generation**, which supplies about
   half of Denmark's electricity.
2. The standard recipe — collect historical weather + target, fit, backtest — gives a *gorgeous*
   backtest, because weather is a strong, clean signal. On observed weather our XGBoost scores a
   **0.82 skill score over persistence**.
3. That backtest is a **temporal leak**. It feeds the model the weather that *actually occurred*.
   In production that weather does not exist yet — you have a **forecast**, which is wrong, and
   more wrong the further out you look.
4. Re-evaluate **the same trained model** on a realistic day-ahead forecast for the *same* target
   hours and the error roughly **triples**. The extra error is the *forecast's*, and no amount of
   model tuning removes it.
5. Because the target's truth (a turbine **power curve**) is **planted**, the error decomposes
   **exactly** — the gap between the two evaluations is 100% the forecast's share.

**Upshot:** evaluate on forecasts, never on observed weather; stop over-tuning the model once it's
the small term; ship **ranges, not points** and score them with **CRPS**; report **skill scores**
against persistence and climatology, not raw RMSE.

---

## What the numbers say

*(flagship site: Horns Rev offshore wind, 2021–2023 hourly ERA5; target in per-unit capacity)*

### The showpiece — the decomposition

![Error decomposition: observed vs forecast](outputs/figures/nb04_decomposition.png)

One trained XGBoost model, two evaluations on the **same** target hours:

| Evaluation | RMSE | What the error is |
|---|---:|---|
| On **observed** weather | **0.063** | the model's own share (irreducible noise + estimation) |
| On **day-ahead (24 h) forecast** | **0.192** | model **+** forecast |
| **Forecast's share** | **0.180** | the gap — ≈ **3.1×** the model's error |

The identity `(y − f(xₒ)) + (f(xₒ) − f(x_f)) = (y − f(x_f))` closes to `7e-18` against the planted
truth — this is an **asserted test**, not a hand-wave.

### The backtest that lies — model vs baselines (on observed weather)

| Model | RMSE | Skill vs persistence | Skill vs climatology |
|---|---:|---:|---:|
| Persistence (tomorrow = today) | 0.435 | — | −0.17 |
| Climatology (seasonal normal) | 0.372 | 0.15 | — |
| Linear (splines + ridge) | 0.060 | 0.86 | 0.84 |
| Gradient boosting | 0.073 | 0.83 | 0.80 |
| **XGBoost** (house default) | 0.077 | **0.82** | **0.79** |

Every learned model crushes both baselines — exactly the "gorgeous backtest" that the forecast then
dismantles. (The smooth planted curve slightly favours splines over trees; all three are the *small*
term once the forecast enters.)

### Error grows with horizon, toward climatology

![Error vs forecast lead time](outputs/figures/nb05_horizon.png)

The same model, evaluated at lead times from 1 h to 16 days. At **1 h** the forecast is near-perfect
(ratio ≈ 1×); by **24 h** the error is ≈ 3× the observed-weather floor; far out it plateaus near the
**climatological RMSE (0.37)** — where a forecast is no better than the seasonal normal.

### Other asserted results

- **Curve recovery:** the model reconstructs the planted power curve to **RMSE 0.069** per unit.
- **Capacity factors are realistic:** Horns Rev offshore **0.45** vs inland Aalborg **0.22**.
- **The forecast is the problem everywhere:** the observed→forecast error ratio runs **3.0–5.5×**
  across all eight modelled sites.
- **Ranges, not points:** a 20-member ensemble is scored with **CRPS**, which rises from **0.017**
  at 1 h to a **0.10** plateau by day 7 — the honest uncertainty growing with lead time.

---

## The three weather endpoints (why the arena is possible)

1. **Observed history** — ERA5 archive, decades of real hourly weather (keyless). Training +
   ground-truth evaluation.
2. **Live forecast** — up to 16 days ahead (keyless). The deployment path.
3. **Archived past forecasts** — *what was actually forecast for a past day.* The piece that makes a
   real-data decomposition possible: for the same hours, compare what was predicted against what
   occurred. (The notebooks use a transparent, seeded, **unbiased** forecast-error model so the
   decomposition is exact and reproducible offline; the real archived-forecast endpoint is wired up
   for the live reality-check.)

---

## Quickstart

```bash
make setup       # install uv, sync deps, register the Jupyter kernel
make test        # offline unit tests (no network)
make notebooks   # execute 01→06 against cached data (< 4 min each)
make run         # the Streamlit app
```

Package manager is **uv** — run project code as `uv run <cmd>`. See `make help` for all targets
(`lint`, `test-cov`, `test-live`, `lab`, `ci`, …).

---

## The notebooks

| # | Notebook | What it shows |
|---|---|---|
| 01 | `the_weather_client` | The keyless client; 13 Danish sites (regions, cities, offshore farms) on a map; real observed wind. |
| 02 | `synthetic_power_from_real_wind` | The planted power curve turns real wind into synthetic generation. |
| 03 | `models_that_recover_the_truth` | Models recover the curve and beat persistence + climatology — the gorgeous backtest. |
| 04 | `the_forecast_is_the_problem` | **The showpiece.** Name the temporal leak; decompose the error observed vs forecast. |
| 05 | `horizon_features_and_regions` | Error vs lead time; feature importance; the story holds across sites. |
| 06 | `what_to_actually_do` | Ship ranges not points; score with CRPS; what to do in practice. |

Each notebook saves its figures to `outputs/figures/` (16 PNGs) and its numbers to `outputs/data/`
(12 JSONs). Every notebook runs in under 4 minutes against cached data.

---

## Project layout

```
src/
  config.py              pydantic-settings over config/settings.yaml (all tunables)
  weather/               the REAL, keyless data layer — standard-library only
    client.py            multi-provider client (Open-Meteo default, Visual Crossing 2nd)
    places.py            5 regions + 5 cities + 3 offshore farms; DK/EN aliases; geocoding
    archive.py           historical OBSERVED weather (ERA5) — training + ground truth
    forecast.py          live forecast, archived past forecasts, + the seeded forecast model
    cache.py             parquet cache (reproducible notebooks, offline CI)
  synthetic/             real weather in, known-truth target out
    power_curve.py       the PLANTED turbine curve
    demand.py            a secondary planted weather→demand model
    generate.py          truth + seeded noise + occasional outages
  models/                baselines, linear, trees, xgb (house default), recover
  evaluation/            decompose (the showpiece), horizon, metrics (RMSE/MAE/CRPS/skill), comparison
  visualisation.py       time series, power curve, decomposition, Denmark map
notebooks/               01 → 06
app/streamlit_app.py     live weather · power-curve lab · model-vs-truth · observed-vs-forecast
config/settings.yaml     single source of truth
tests/                   offline unit tests + fixtures; one DK_LIVE-gated live suite
```

---

## Data, attribution & licensing

- **Weather data: [Open-Meteo](https://open-meteo.com/)** (ERA5 archive + forecast), used under
  **CC BY 4.0 — non-commercial**. Attribution appears in every notebook, in the app, and on every
  saved figure. The commercial-friendly fallback is **[Visual Crossing](https://www.visualcrossing.com/)**
  (with its own credit line).
- **Keyless only.** No API keys, no registration, no `.env` secrets, no scraping. Every response is
  cached to parquet so a repeat request never hits the network.
- **Code licence:** Apache-2.0 (see `LICENSE`). The target is synthetic *by design*; the covariates
  (wind, temperature, cloud, radiation, pressure) are **real** Danish weather.

---

## Reproducibility & testing

- The synthetic target and all splits are **seeded** (`config/settings.yaml`).
- `make test` is **fully offline** — a fake transport + parquet fixtures; CI never touches the
  network. The only networked tests live in `tests/test_live.py`, gated behind `DK_LIVE=1`.
- The headline claims are **asserted, not just plotted**: the planted curve is correct, a model
  recovers it within tolerance, and the decomposition sums exactly with forecast error > observed
  error.

---

## Related projects

Sibling "101" and "arena" projects from [github.com/Dima806](https://github.com/Dima806) that this
one talks to:

- **[prediction_intervals_arena](https://github.com/Dima806/prediction_intervals_arena)** — five ways
  to put an honest uncertainty range on a prediction, scored on whether the 90% interval really covers
  90%. *The "ship ranges, not points" argument, in full.*
- **[train_test_leakage_demo](https://github.com/Dima806/train_test_leakage_demo)** — realistic
  examples of train/test data leakage. *Here, the weather itself is the temporal leak.*
- **[cv_arena](https://github.com/Dima806/cv_arena)** — the five ways cross-validation silently
  inflates your score, including splitting time-ordered data at random. *Why the observed-weather
  backtest looks so good and lies.*
- **[forecasting_arena](https://github.com/Dima806/forecasting_arena)** — a head-to-head of forecasting
  approaches across datasets. *The deployment path done properly.*
- **[calibration_arena](https://github.com/Dima806/calibration_arena)** — five probability-calibration
  methods incl. conformal prediction. *Honest uncertainty, the classification cousin of CRPS.*
- **[marketing_mix_101](https://github.com/Dima806/marketing_mix_101)** — attributing an outcome to its
  drivers. *Weather-as-a-driver, in a marketing setting.*
- **[timeseries_101](https://github.com/Dima806/timeseries_101)** — what makes time-ordered data
  different from every other dataset. *The temporal structure this project exploits.*
- **[greater_london_apartment_price](https://github.com/Dima806/greater_london_apartment_price)** — a
  map-first Streamlit app over geographic open data. *The open-data, map-first sibling.*

---

## Key references

- Open-Meteo — Zippenfenig (2023)
- ERA5 reanalysis — Hersbach et al. (2020)
- Turbine power curve — Manwell et al. (2009)
- CRPS — Gneiting & Raftery (2007)
- Limits of numerical weather prediction skill — Bauer et al. (2015)
