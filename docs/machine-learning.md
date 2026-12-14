# Machine Learning and Volatility Forecasting

## Overview

QuantScope provides a financial volatility forecasting subsystem
that compares statistical baselines and supervised machine learning
models using chronological historical market observations.

The subsystem supports historical research, model selection,
walk-forward evaluation, feature interpretation, latest-origin
forecasts, and trusted local model persistence.

It forecasts annualized realized volatility rather than future
asset prices or investment returns.

## Supported Models

| Model | Category |
| --- | --- |
| Historical volatility | Statistical |
| EWMA | Statistical |
| Historical mean | Statistical |
| Ridge regression | Machine learning |
| Random forest regression | Machine learning |
| Histogram gradient boosting | Machine learning |

The default application-facing forecasting method is EWMA.

Machine learning is not automatically preferred over statistical
methods. Historical model selection is determined by validation RMSE.

## Market Data

Historical financial prices are retrieved through the existing
QuantScope PostgreSQL market data interface.

The research dataset contains 15 supported assets and 18,870 daily
price observations covering January 2020 through December 2024.

The default forecasting price field is adjusted_close.

Historical data is intended for local research and demonstration.
Redistribution and public deployment require appropriate market
data permissions.

## Forecasting Objective

For a forecast origin t and forecast horizon h, the target is:

    sigma(t, h) = sqrt((252 / h) * sum(r(t+j)^2))

where j ranges from 1 through h and r represents daily log returns.

The default horizon is 21 observed trading sessions.

The annualization factor and forecasting horizon are configurable.

Volatility values are represented internally as decimals. A
forecast of 0.15 represents 15% annualized volatility.

The target measures the root mean square of subsequent returns.
It is not a forecast of the direction of asset prices.

## Feature Engineering

The default configuration produces 20 features:

- Daily log return.
- Absolute daily return.
- Squared daily return.
- Realized volatility over 5, 10, 21 and 63 observations.
- Downside volatility over the same four windows.
- Mean log return over the same four windows.
- Momentum over the same four windows.
- Exponentially weighted volatility.

All features use observations available through the forecast
origin, including the closing price at that origin.

Incomplete warm-up rows are excluded from supervised training.

## Chronological Dataset Construction

Every supervised observation contains:

- Feature date.
- Financial feature vector.
- Forward volatility target.
- Target availability date.

Target availability dates are determined from actual positions
in the historical observation index rather than calendar-day
arithmetic.

The final forecast-horizon observations have complete features
but unavailable forward labels. These remain available for
inference and are excluded from supervised training.

## Leakage-Safe Temporal Splitting

The default supervised split is:

- Training: 60%.
- Validation: 20%.
- Testing: approximately 20%.

Training and validation sizes are independently rounded down.
The test partition receives the remaining observations.

Training targets must end strictly before validation begins.
Validation targets must end strictly before testing begins.

Observations whose forward target windows cross these
boundaries are purged.

For the default SPY dataset:

| Partition | Observations |
| --- | ---: |
| Historical prices | 1258 |
| Supervised observations | 1174 |
| Retained training samples | 683 |
| Retained validation samples | 213 |
| Test samples | 236 |
| Purged observations | 42 |
| Unlabeled inference rows | 21 |

## Model Training

Ridge regression uses a StandardScaler pipeline fitted only
on eligible training observations.

Random forest and histogram gradient boosting use controlled
model complexity and deterministic random seeds.

The machine learning target transformation is log1p.
Predictions are transformed back using expm1 and clipped
at zero to ensure nonnegative volatility estimates.

Gradient boosting automatic early stopping is disabled to
avoid an internal randomized validation split.

Initial hyperparameters are deliberately conservative and
are not claimed to be globally optimized.

## Walk-Forward Evaluation

Three training policies are supported:

- Fixed: fit once at the beginning of the evaluation period.
- Expanding: retain all eligible historical training samples.
- Rolling: retain the latest eligible training samples.

Default periodic retraining occurs every 21 observations.

The default rolling training window contains up to 504
eligible samples.

At every retraining origin, the complete target window for
each training observation must already have ended.

Previously purged labels may become eligible later when
their complete forward windows are observable.

## Model Selection

The six forecasting methods and three training policies
produce 18 validation candidates.

Candidates are ranked using validation RMSE.

Exact ties are resolved deterministically using predefined
model and policy priority rules.

Statistical baselines are legitimate winning candidates.

The selected model and training policy remain unchanged
throughout reserved test evaluation.

Periodic test retraining may incorporate earlier test-period
labels after those labels become observable. This is a
sequential out-of-sample protocol, not evaluation of a
permanently frozen estimator.

## Evaluation Metrics

The forecasting subsystem reports:

- Mean absolute error (MAE).
- Root mean squared error (RMSE).
- Median absolute error.
- Mean forecasting bias.
- Coefficient of determination (R-squared).
- QLIKE variance loss.
- Correlation.
- Mean actual and predicted volatility.

Bias is defined as predicted volatility minus actual volatility.

QLIKE operates on squared volatility values, corresponding
to variance forecasts. A variance floor of 1e-12 is applied
to avoid undefined ratios and logarithms.

Undefined R-squared and correlation values are represented
as None in individual metric results.

## Historical Research Results

The following models were selected using the validation
period and subsequently evaluated on reserved historical
test observations.

RMSE values are expressed in annualized volatility
percentage points.

| Asset | Selected model | Policy | Validation RMSE | Test RMSE |
| --- | --- | --- | ---: | ---: |
| SPY | Ridge | Rolling | 2.5807 | 3.9894 |
| AAPL | EWMA | Fixed | 5.3706 | 6.3004 |
| NVDA | Historical mean | Fixed | 18.4066 | 13.9033 |
| GLD | Historical mean | Rolling | 4.0030 | 3.5276 |
| TLT | Ridge | Rolling | 3.4961 | 3.2953 |

The reserved test forecast origins range from December 22,
2023 through November 29, 2024. The final target becomes
observable on December 31, 2024.

SPY rolling Ridge achieved approximately 8.56% lower test
RMSE than its validation-selected EWMA benchmark.

TLT rolling Ridge achieved approximately 32.16% lower test
RMSE than its validation-selected rolling historical mean.
Its improvement against the fixed historical mean was
approximately 1.43%.

The latter distinction is important because benchmark
choice materially affects the reported relative improvement.

GLD's selected rolling historical mean underperformed its
fixed historical mean during testing. The selected policy
was not changed retrospectively.

All five selected strategies produced negative test R-squared.

These results demonstrate the value of objective model
comparison rather than unconditional preference for
machine learning.

## Interpretability

The subsystem supports:

- Standardized Ridge regression coefficients.
- Random forest impurity-based feature importance.
- Permutation importance for all three ML models.

Permutation importance measures the change in forecasting
RMSE after disrupting an individual feature.

SPY's diagnostic Ridge model relied most strongly on
five-observation realized volatility.

For TLT, all three diagnostic ML models identified
63-observation downside volatility as their most important
permutation feature.

These findings describe predictive reliance and do not
establish causation.

The diagnostic experiments represent individual estimators,
not the complete sequence of periodically retrained models.

## Model Persistence

Trained ML estimators can be stored in trusted local
artifact directories.

Each artifact contains:

    model.joblib
    metadata.json

Metadata includes:

- Artifact schema version.
- Creation timestamp.
- Runtime library versions.
- Financial feature schema.
- ML configuration.
- Training chronology.
- Training sample count.
- Serialized model size.
- SHA-256 checksum.

Loading requires explicit trust and matching runtime versions.

Joblib uses pickle-based serialization and may execute code
during deserialization. Never load untrusted artifacts.

Checksums protect against accidental corruption, not
malicious replacement of both model and metadata.

Artifacts are excluded from Git.

The current implementation is intended for trusted,
single-user local storage. It is not a production model registry.

Artifact metadata does not independently bind the estimator
to a specific asset symbol or input data fingerprint.

## Python Service Interface

Generate a latest-origin forecast:

```python
from datetime import date

from quantscope.ml.service import forecast_market_volatility

result = forecast_market_volatility(
    "SPY",
    date(2020, 1, 1),
    date(2025, 1, 1),
    model_name="ridge",
    training_window=504,
)

print(result.summary())
```

Run historical model selection and reserved testing:

```python
from datetime import date

from quantscope.ml.service import research_market_volatility

result = research_market_volatility(
    "SPY",
    date(2020, 1, 1),
    date(2025, 1, 1),
    retrain_interval=21,
    rolling_train_samples=504,
)

print(result.summary())
```

The latest-origin service refits the specified model using
eligible historical labels. It does not automatically
reproduce the retraining schedule of a historical experiment.

## Command-Line Interface

Display available options:

```powershell
python scripts/run_volatility_forecast.py --help
```

Generate a rolling Ridge forecast:

```powershell
python scripts/run_volatility_forecast.py --symbol SPY --model ridge --training-window 504
```

Generate a statistical forecast:

```powershell
python scripts/run_volatility_forecast.py --symbol AAPL --model ewma
```

Use a different forecasting horizon:

```powershell
python scripts/run_volatility_forecast.py --symbol SPY --model ridge --horizon 5
```

Run historical research:

```powershell
python scripts/run_volatility_forecast.py --symbol SPY --research
```

Generate JSON output:

```powershell
python scripts/run_volatility_forecast.py --symbol SPY --model ridge --json
```

Save a model to a new trusted local artifact directory:

```powershell
python scripts/run_volatility_forecast.py --symbol SPY --model ridge --save-model models/volatility/spy_example
```

Existing artifact directories are not overwritten.

## Verification Scripts

The following scripts reproduce historical research and
engineering verification experiments:

- scripts/verify_ml_baselines.py
- scripts/verify_ml_models.py
- scripts/verify_ml_walk_forward.py
- scripts/verify_ml_experiment.py
- scripts/verify_ml_interpretability.py
- scripts/verify_ml_persistence.py

## Testing

Run ML unit tests:

```powershell
python -m pytest tests/unit -k "test_ml_" -q -W error
```

Run PostgreSQL ML integration tests using the explicitly
configured disposable test database:

```powershell
python -m pytest tests/integration/test_ml_integration.py -v
```

The integration fixtures validate database identity before
performing test setup and cleanup operations.

The development database must never be used for destructive
integration testing.

## Limitations

The research dataset ends in December 2024. Forecasts
generated from this dataset are historical forecasts,
not current market predictions.

Financial observations are subject to regime changes,
distribution shift, data revisions and model uncertainty.

The historical adjusted-price dataset is not a fully
point-in-time market data archive.

Overlapping forward volatility targets introduce dependence
between consecutive forecast errors.

The reserved test-period aggregate statistics were inspected
during engineering verification. The test period should
therefore not be described as a completely blind holdout.

No statistically significant superiority is claimed.

Permutation importance disrupts temporal relationships and
may underestimate or redistribute the importance of
correlated features.

The subsystem produces point forecasts rather than
calibrated prediction intervals.

Historical forecasting accuracy does not establish future
profitability or justify investment recommendations.

## Application Integration

The unified forecasting service is designed to support
subsequent FastAPI and React integration.

Expensive historical research and repeated model training
should be subject to workload limits and controlled execution.

Arbitrary user-supplied Joblib artifacts must not be accepted
through public API endpoints.

Model inference caching, asset-bound provenance, controlled
artifact deployment and production monitoring are potential
extensions.
