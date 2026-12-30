# Mistakes 

- Negative equity -> produces NaNs (fractional powers on negative numbers)
- Did not implement maintenance margin (if equity is negative)

- Not correctly setting up the main (i.e., not writing if `__name__ == "__main__":`)
- naming conventions across library (i.e., pandas using "1D" whereas yfinance uses "1d")
- Cache the data first -- quicker data reads 
- forget to call `.mean()` after rolling
- To liquidate (`"margin_liquidation"`), I need to trade $-q$, not $q$
- The `signals` in the engine also need to be shifted by 1: we only have information available from $t-1$. 
    - Correct way to approach it is (1) calculate signal from close $t$ (i.e., t-1) and (2) execute signal at next bar
    - In the case of SMA, for a decision at $t$, the signal is computed at $t-1$. At $t-1$, the SMA is from $t-2$ onwards. Only at the end of the day, do we observe $t-1$. Therefore, at the end of the day, we have an idea of what we're supposed to do.
- Handle division by zero possibilities 
- Bad data isn't just missing or not formatted correctly, but also NaNs, missing, or negative prices
- Convert the pandas Series into numpy arrays (for safe integer-indexing)
- **Estimation uncertainty**: asks how much confidence we should place in that observed growth rate.
- **Forecasting**: asks what return we expect the strategy to generate in the future.
- Sample period (i.e., dates) are also important to look out for
- Overflow/Underflow possible with the returns (due to multiplication behaviour) -> work with log returns instead to mitigate issue -> log space improves **numerical stability** (vectorisation improves computational efficiency)
- Volatility measures dispersion, NOT shape of return distribution (hence metrics like drawdown, skewness, kurtosis, and tail risk)
- Sample VARIANCE is unbiased. By Jensen's, the sample STD is NOT unbiased (but only slighly biased)
- Positive autocorrelation -> conventional annualised sharpe overstates (because denominator is larger)
- Effective Annual Rate (EAR) -> Actual annual rate 
    - Nominal Annual Rate: Quoted rate divided into periodic rates

### Weaknesses of Sortino -> combines return measure with downside-risk measure
- Threshold sensitivty (MAR)
- Tail sensitivity -> downside deviation tells us the magnitude of the drawdown, but doesn't tell us the shape or the probability
- Sample sensitivity -> a strategy with few observed losses can have an artificially high Sortino

- Don't forget to use `np.expm1` and `np.log1p` for numerical stability in converting annual into periodic -> `daily = np.expm1(np.log1p(annual) / periods)`
- Sortino: don't forget the 0/0 case

### Calmar
- Measures a ratio, not an amount of risk/return 
- Highly dependent on measurement window (for beginning and end)
- Don't forget to handle the 0/0 case

- `.pivot()` doesn't allow duplicates, whereas `.pivot_table()` does (assuming default of `agg_func('mean')`)

- Abuse the `.resample` method to convert between daily to monthly (`ME`) (a temporary series can be created with 1 + ...)
    - Reasons for monthly (aside from preference):
        1. Investment horizon
        2. Noise reduction (at cost of fewer observations)
        3. Reporting and risk monitoring (i.e., many reports happen at month end)

- Reasons missing data is bad:
    1. Incorrect compounding (silently excluded -> over/under estimating)
    2. Misalgined observations
    3. Biased statistics (missingness may not be random)
    4. Stale prices (`ffill`) (forward filling prices generates artificial zeros)

- For monthly rebalancing: 
    1. Calculate monthly compounded returns for each asset.
    2. Multiply each month's asset returns by the portfolio weights at the beginning of that month.
    3. Update the weights for the following month according to the rebalancing policy.

- Regarding correlation:
    - Rising correlation does not automatically mean you should sell. It may mean diversification benefits have deteriorated, so a portfolio manager might investigate: 
        - reducing exposure, 
        - changing weights, 
        - or adding a hedge. 
    The decision depends on expected returns, volatility, risk contribution, liquidity and transaction costs.

The autocorrelation (in `sharpe_se`) affects the variance of the sample mean ESTIMATOR.