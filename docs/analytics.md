# Quantitative Analytics Engine

## Overview

The QuantScope analytics engine provides reusable financial
calculations for historical market analysis, risk measurement,
and future portfolio optimization.

The implementation separates market data retrieval, numerical
validation, financial calculations, and application-level
orchestration.

## Architecture

| Module | Responsibility |
|---|---|
| market_data.py | PostgreSQL retrieval and price alignment |
| validation.py | Numerical and structural input validation |
| exceptions.py | Domain-specific analytics exceptions |
| returns.py | Returns, compounding, and investment growth |
| performance.py | Annualized returns and risk-adjusted ratios |
| risk.py | Volatility and downside deviation |
| drawdown.py | Capital losses and drawdown duration |
| tail_risk.py | Historical and parametric VaR and Expected Shortfall |
| dependence.py | Covariance, correlation, and portfolio risk |
| service.py | Unified historical analytics interface |

The numerical calculation modules operate independently of
database connectivity.

## Historical Data

The development dataset contains:

- 15 financial assets.
- 10 equities and 5 exchange-traded funds.
- 18,870 historical daily price records.
- 1,258 price observations per asset.
- 1,257 return observations per asset.
- Observations from January 2, 2020, through December 31, 2024.

Historical date ranges use inclusive start dates and exclusive
end dates.

Adjusted closing prices are used by default. Unadjusted closing
prices can also be selected explicitly.

Prices must be aligned across requested assets. Missing
observations are not silently interpolated or forward-filled.

## Financial Methodology

### Returns

Simple return:

    r[t] = P[t] / P[t-1] - 1

Logarithmic return:

    log_return[t] = ln(P[t]) - ln(P[t-1])

Cumulative return:

    cumulative_return[t] = product(1 + r[i]) - 1

Total return:

    total_return = final_price / initial_price - 1

Investment wealth:

    wealth[t] = initial_investment * P[t] / P[0]

### Annualized Performance

Geometric annualized return:

    annual_return = exp(N * mean(log(1 + r))) - 1

Annualized arithmetic return:

    arithmetic_return = N * mean(r)

N represents the configured number of return periods per year.

The default value is 252 for daily trading observations.

### Volatility

Periodic volatility uses the sample standard deviation with
one degree of freedom adjustment (ddof=1).

Annualized volatility:

    annual_volatility = periodic_volatility * sqrt(N)

Annualization assumes that variance scales proportionally
with time.

### Risk-Free Rate

The effective annual risk-free rate is converted to the
corresponding periodic rate:

    periodic_rf = (1 + annual_rf)^(1/N) - 1

The default annual risk-free rate is zero.

This is a configurable analytical assumption, not a live
risk-free market rate.

### Sharpe Ratio

    excess_return = return - periodic_rf

    sharpe = sqrt(N) * mean(excess_return)
             / sample_std(excess_return)

The Sharpe ratio is undefined when return volatility is zero.

### Sortino Ratio

    downside = min(return - periodic_target, 0)

    downside_deviation = sqrt(mean(downside^2))

    sortino = sqrt(N) * mean(return - periodic_target)
              / downside_deviation

Downside deviation uses all observations in its denominator.

The annual risk-free rate is also used as the target return
in the unified analytics service.

### Drawdown

    running_peak[t] = max(P[0], ..., P[t])

    drawdown[t] = P[t] / running_peak[t] - 1

    maximum_drawdown = min(drawdown)

Drawdowns are represented using negative decimal values.

Drawdown duration measures consecutive observations below
the running peak. Duration is measured in trading observations,
not calendar days.

Unrecovered drawdowns are included in duration calculations.

### Historical Value at Risk

Losses are defined as negative simple returns:

    loss = -return

Historical Value at Risk uses the empirical inverse cumulative
distribution function at the selected confidence level.

A positive VaR represents a loss threshold. Negative values
are permitted when the estimated loss quantile implies a gain.

### Historical Expected Shortfall

Expected Shortfall measures the mean loss within the worst
specified fraction of the empirical loss distribution.

Fractional observation weighting is used to represent the
requested tail probability accurately.

### Parametric Tail Risk

Parametric VaR and Expected Shortfall assume normally
distributed returns.

    VaR = -mean_return + volatility * normal_quantile

    ES = -mean_return
         + volatility * normal_pdf(normal_quantile)
           / (1 - confidence_level)

Sample volatility is used for the normal distribution model.

Tail risk measurements retain the frequency of the input
returns. Daily returns produce daily VaR and Expected Shortfall.

### Covariance and Correlation

Sample covariance matrices are calculated with ddof=1.

Annualized covariance:

    annual_covariance = N * periodic_covariance

Pearson and Spearman correlations are supported.

Rolling Pearson correlation requires aligned observations.
Incomplete initial windows and constant-return windows can
produce undefined values.

### Portfolio Risk

Portfolio variance:

    portfolio_variance = weights.T @ covariance @ weights

Portfolio volatility:

    portfolio_volatility = sqrt(portfolio_variance)

Portfolio weights are aligned using asset labels.

Covariance matrices must be symmetric and positive
semidefinite within numerical tolerances.

Portfolio weights must sum to one. The underlying mathematical
functions support negative weights, while future portfolio
construction modules will define additional investment
constraints.

## Unified Analytics Service

The service supports configurable:

- Asset selection.
- Historical start and end dates.
- Price field.
- Annualization frequency.
- Effective annual risk-free rate.
- Tail risk confidence level.
- Initial investment per asset.

The service returns eleven DataFrames:

1. Historical prices.
2. Simple returns.
3. Logarithmic returns.
4. Cumulative returns.
5. Investment wealth.
6. Drawdowns.
7. Periodic covariance.
8. Annualized covariance.
9. Pearson correlation.
10. Spearman correlation.
11. Financial summary.

The summary contains sixteen financial metrics per asset.

Financial calculations retain decimal precision internally.
Percentage conversion and rounding belong to the presentation
layer.

## Command-Line Usage

Default historical analysis:

    python scripts/run_analytics.py

Customized analysis:

    python scripts/run_analytics.py --symbols AAPL MSFT SPY GLD TLT --start 2022-01-01 --end 2025-01-01 --risk-free-rate 0.03 --confidence-level 0.99 --initial-investment 25000

The initial investment applies independently to each asset.
It is not a shared portfolio capital allocation.

## Verification

Dedicated verification scripts:

    python scripts/verify_analytics_data.py
    python scripts/verify_financial_returns.py
    python scripts/verify_financial_performance.py
    python scripts/verify_financial_risk.py
    python scripts/verify_financial_dependence.py
    python scripts/run_analytics.py

These scripts compare calculated financial results against
mathematical identities and independent numerical calculations.

## Automated Testing

Local verification on December 6, 2026:

| Test category | Passing tests |
|---|---:|
| Foundation and database unit tests | 144 |
| Quantitative analytics unit tests | 541 |
| Database and loader integration tests | 32 |
| Analytics integration tests | 18 |
| Total | 735 |

Combined statement and branch coverage: 99.04%.

The PostgreSQL integration suite uses a disposable database
with synthetic financial observations.

The test suite does not require live market data downloads.

## Development Benchmark

Full analysis of the 15-asset development dataset:

- 18,870 historical price observations.
- 18,855 simple return values.
- 11 analytical DataFrames.
- 240 financial summary values.
- 0.6358 seconds for retrieval and calculations.
- 0.6565 seconds for complete CLI execution.

These are observed local development benchmarks, not
production performance guarantees.

## Limitations

- Historical performance does not predict future returns.
- Financial relationships can change across estimation windows.
- Normal distribution models may underestimate extreme risks.
- Parametric loss estimates may exceed economically feasible
  losses for an unleveraged investment.
- Historical tail estimates are sensitive to sample size.
- Annualized estimates from short periods can be misleading.
- The current service requires all mandatory metrics to be
  defined. Partial results are not yet supported.
- Extreme floating-point inputs and nearly constant returns
  require additional numerical hardening.
- Missing sessions shared by every asset are not independently
  detected using an official exchange calendar.
- The current dataset represents a selected asset universe
  rather than the entire financial market.
- The current daily volatility summary field assumes daily
  input observations.
- Transaction costs, taxes, and market impact are excluded.
- Portfolio covariance calculations are not a complete
  investment strategy backtest.
- Data redistribution rights must be resolved before public
  deployment of provider-sourced market data.

QuantScope is a financial research and software engineering
project, not an investment advisory service.
