# Your Model Is Fine. The Forecast Is the Problem.

A wind-power model that aces its backtest, then triples its error on a real forecast, and a planted truth that shows almost none of the gap is the model's.

Pick almost any weather-driven prediction problem and the recipe is the same. Wind-power output, electricity demand, store footfall, tomorrow's delivery volume: the thing you care about is mostly a function of the weather. So you pull a few years of historical weather, line it up with the target, fit a model, and backtest. The backtest looks wonderful, because weather is a strong, clean signal and a modern model picks it up with ease.

That wonderful backtest is a lie, and I want to put an exact number on the lie. **The problem is not the model. It is the weather you trained on.** A historical backtest feeds the model the weather that actually occurred. On the day you have to predict, that weather does not exist yet. You have a forecast of it, and a forecast is wrong, more wrong the further ahead you look.

So I built the whole thing from scratch on a 2-core machine with no GPU. The inputs are real, keyless Danish weather from the Open-Meteo archive: wind, temperature, cloud, radiation and pressure, hourly, 2021 to 2023, for thirteen sites around Denmark. The target is synthetic on purpose. I planted its true generating function, a turbine power curve, so that for any model I can ask not just how close it is but how much of the error is the model's and how much is the forecast's. Every number and figure below comes from a notebook in the repository. The flagship is wind power, a fair pick for Denmark, where wind supplies roughly half the country's electricity.

## Real wind, a target I planted

I resolve thirteen Danish places: five regions, five cities, and three offshore wind farms, among them Horns Rev in the North Sea, Anholt in the Kattegat, and Kriegers Flak in the Baltic.

![nb01_denmark_sites.png](outputs/figures/nb01_denmark_sites.png)

A turbine turns wind into power along a known curve. Below a cut-in speed of about three meters per second it makes nothing. From there to a rated speed of thirteen it rises with the cube of wind speed, because the power in moving air grows with the cube of its speed. At rated speed it reaches full capacity and holds flat, and above a cut-out speed of twenty-five it shuts off and drops to zero.

![nb02_power_curve.png](outputs/figures/nb02_power_curve.png)

I run the real wind through that curve, add a little output noise and the odd forced outage, and get a synthetic generation series whose truth I know exactly. Plot it against the wind that made it and the curve sits right there in the points.

![nb02_wind_vs_generation.png](outputs/figures/nb02_wind_vs_generation.png)

The capacity factors land where real Danish sites sit, about 0.45 for Horns Rev offshore down to about 0.22 for a calmer inland city like Aalborg. The weather and the geography are real. Only the turbine is invented, so the rest of the article can be exact instead of hand-waved.

## The backtest that looks too good

Now the standard recipe. I build features from the weather, hold out the last quarter as a test set, and train the usual models: a spline linear model, gradient boosting, and XGBoost as the house default. I keep two baselines any honest evaluation needs: persistence, which says tomorrow looks like today, and climatology, the seasonal and hourly average. As a sanity check I ask each model to rebuild the planted curve from its predictions; it comes back to a root-mean-square error of about 0.069 per unit against the true curve.

![nb03_skill_scores.png](outputs/figures/nb03_skill_scores.png)

The skill scores, one minus the model's error divided by a baseline's error, are the kind of thing you put on a slide and feel good about. XGBoost reaches a 0.82 skill over persistence and 0.79 over climatology. Its test error is about 0.077 per unit, against 0.435 for persistence and 0.372 for climatology. Every learned model beats both baselines by a wide margin. This is where most weather-driven projects stop and declare victory. They should not, because none of that weather will be available on the day.

## The weather you trained on does not exist yet

Here it is, said plainly. **Evaluating on observed weather is a temporal leak, and the leaking variable is the weather itself.** When you predict tomorrow's wind power, tomorrow's wind has not blown yet. You have a forecast of it.

A forecast is not the truth shifted by a constant. It is the truth plus an error that grows with lead time: nearly perfect one hour out, barely better than the seasonal normal ten days out. To keep this reproducible and offline, I model it openly: observed weather plus an unbiased, time-correlated error whose spread grows with lead time and settles, far out, at the natural spread of the weather itself. No bias, no quiet nudge toward the answer.

![nb04_forecast_vs_observed_wind.png](outputs/figures/nb04_forecast_vs_observed_wind.png)

At a day ahead the forecast wind scatters evenly around the truth. It is not wrong on average. It is just uncertain, and that turns out to be enough.

## The decomposition

Here is the move the project is built around. I take one trained model and score it twice on the same hours: once on the observed weather, once on the forecast for those hours. Because I planted the target's truth, the forecast run's error splits into an exact sum: the error the model makes even on perfect weather, plus the error that comes purely from the weather being a forecast.

![nb04_decomposition.png](outputs/figures/nb04_decomposition.png)

On observed weather the model's error is about 0.063 per unit. On the day-ahead forecast it is about 0.192. **The difference belongs to the forecast, and it is the large term.** The forecast run is about 3.1 times the error of the observed run, and the forecast's own share of roughly 0.180 dwarfs the model's 0.063. The two pieces add back to the whole to seventeen decimal places, which is to say exactly. This is not a plot I eyeballed. It is an identity the test suite checks on every row.

![nb04_timeseries.png](outputs/figures/nb04_timeseries.png)

Put the two prediction runs next to the truth and you can watch it happen. On observed weather the model shadows the truth. On the forecast it drifts off, not because it got worse but because its inputs did. **Hold the weather at the truth and the model is nearly perfect; swap in the forecast and the error appears.** No amount of tuning touches that gap, because the gap was never the model's.

## The error grows with how far ahead you look

If the forecast is the problem, the error should grow with forecast lead time, and it does. I sweep the horizon from one hour to sixteen days and re-score the same model at each step.

![nb05_horizon.png](outputs/figures/nb05_horizon.png)

One hour out, the forecast error is barely above the model's own floor. By a day ahead it is about three times that floor. By a week it flattens near the climatological error, where a forecast has decayed to no better than the seasonal normal. That shape, easy nearby and hopeless far out, is not a quirk of my error model. It is the central fact of numerical weather prediction, and it caps every weather-driven model whether the author notices or not. The planted curve depends on wind alone, and the model agrees: wind at hub height dominates its feature importance, the other variables far behind.

![nb05_site_comparison.png](outputs/figures/nb05_site_comparison.png)

And it is not one site's quirk. Across all eight modelled sites the observed-to-forecast error ratio runs from about three to about five and a half, larger for the calmer inland cities and smaller for the windy offshore farms, which sit more often on the steep middle of the curve. Everywhere, the forecast error is the one that counts.

## A forecast is a distribution, so predict a range

If the input is uncertain, an honest prediction is a range, not a single number. I turn the forecast into a small ensemble, push each member through the model, and read off an interval.

![nb06_prediction_intervals.png](outputs/figures/nb06_prediction_intervals.png)

A point forecast claims a precision it does not have; the band says what you actually know, more at short lead and less at long. To score a range you need a proper rule rather than RMSE, and the standard one is the continuous ranked probability score, or CRPS. It climbs from about 0.017 at one hour to about 0.10 by a week, then levels off, telling you the truth about the model's own uncertainty.

## What to take away

**Evaluate on the forecast you will actually have, not the weather that already happened.** The observed-weather backtest is a temporal leak that will flatter your model by a factor of three or more. Once you fix the evaluation, the model is usually the small term, here about 0.063 against the forecast's 0.180, so stop tuning it and start budgeting for the forecast. And since a forecast is a distribution, ship a range, score it with CRPS, and report skill against persistence and climatology rather than a bare RMSE, because a number with no baseline cannot tell a good day from an easy one.

One caveat. The exact three-times figure belongs to this project, since I set the curve, the noise, and the shape of the forecast error that produce it, so take the multiple as an illustration. The mechanism is not. A weather-driven model's error really does split into a model part and a forecast part, the forecast part really does dominate, and it really does grow with lead time toward climatology. That is how forecasts behave, and it is why the discipline worth keeping is to test on the forecast you will actually have.

## Run it yourself

The full project is keyless, open-source, and runs in a free 2-core Codespace with no GPU: a standard-library weather client, the planted curve, six notebooks, a Streamlit app, and a test suite that checks every headline number against the known truth.

https://github.com/Dima806/denmark_weather_arena

Weather data comes from Open-Meteo under CC BY 4.0 for non-commercial use, with Visual Crossing as the commercial-friendly fallback. The attribution shows in every notebook, in the app, and on every saved figure.

A few companion projects:

Forecasts are distributions, so predict a range:
https://github.com/Dima806/prediction_intervals_arena

The same leak, hiding in the train-test split:
https://github.com/Dima806/train_test_leakage_demo

Five ways cross-validation inflates the same kind of score:
https://github.com/Dima806/cv_arena

Forecasting approaches compared head to head:
https://github.com/Dima806/forecasting_arena

What makes time-ordered data different:
https://github.com/Dima806/timeseries_101

Tags: Machine Learning, Data Science, Forecasting, Time Series, Wind Energy
