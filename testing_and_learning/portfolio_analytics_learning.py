"""
    Conventions: returns are simple per-period returns; `periods` is bars per year
    (252 daily); rf is an ANNUAL rate; kurtosis is NON-excess (normal = 3).
"""
import numpy as np
from numbers import Real
from scipy import stats

TRADING_DAYS = 252 
# ============================================================================
# 1. Performance and drawdown
# ============================================================================

# TODO: Maximum drawdown and time under water.
# Historical VaR and CVaR.
# Skewness and kurtosis.
# Worst rolling-period returns.
# Performance under market stress.

# check that the periods is a positive integer
def _validate_periods(periods):  # TODO: Rename to 'validate positive int' or similar
    if isinstance(periods, (bool, np.bool_)) or not isinstance(periods, (int, np.integer)):
        raise TypeError("Periods must be an integer")
    
    if periods <= 0:
        raise ValueError("periods must be positive")

# TODO: make a 'validate sample length' or something
def _validate_returns(r, ndim: int | None = None):
    # TODO: support multiple dimensions
    if r.ndim == 0:
        raise ValueError("Returns must be at least a 1D array")

    if ndim is not None and r.ndim != ndim:
        raise ValueError(f"Returns must be a {ndim}D array, got {r.ndim}D")
    
    # if r is empty
    if r.size == 0: raise ValueError("Return array is empty")
    
    # if r has any non-finite values
    if not np.isfinite(r).all(): 
        raise ValueError("Return array contains non-finite values (NaN or inf)")
    
def _max_consecutive_true(mask):  # TODO: Thoroughly review
    """Return the maximum length of contiguous True values in a 1D boolean array."""
    if mask.size == 0 or not np.any(mask):
        return 0

    # Pad with False on both sides to detect transitions into/out of True runs
    padded = np.concatenate(([False], mask, [False]))
    changes = np.flatnonzero(padded[1:] != padded[:-1])
    # Even indices are run starts, odd indices are run ends
    # bc of initial padding, which false means no underwater
    run_lengths = changes[1::2] - changes[::2]  # get run lengths
    return int(np.max(run_lengths))

def _annual_to_periodic_rf(rf: float, periods) -> float:
    if isinstance(rf, (bool, np.bool_)) or not isinstance(rf, Real):
            raise TypeError("rf must be a numeric scalar")

    rf = float(rf)
    if not np.isfinite(rf) or rf <= -1.0:
        raise ValueError("rf must be finite and greater than -1")

    # log1p(x) -> log(1 + x) | expm1(x) -> e^x - 1 => more numerically stable
    rf_period = np.expm1(np.log1p(rf) / periods)
    return rf_period

def annualised_return(r, periods: int | np.integer = TRADING_DAYS) -> float:
    # convert to numpy
    r = np.asarray(r, dtype=np.float64)
    
    # validate periods & returns 
    _validate_periods(periods)
    _validate_returns(r)
    
    # if any r < -1.0
    if (r < -1.0).any(): raise ValueError("Return array cannot have a loss exceeding 100%")
    
    # if there is any -1.0 returns 
    if np.any(r == -1.0): return -1.0
    
    growth = np.prod(1.0 + r)
    return float(growth ** (periods / len(r)) - 1.0)

def annualised_vol(r, periods: int | np.integer = TRADING_DAYS) -> float:
    r = np.asarray(r, dtype=np.float64)
    
    _validate_periods(periods)
    _validate_returns(r)
    
    # additional check: must have >= 2 obs.
    if len(r) < 2:
        raise ValueError("Must have at least 2 observations")
    
    return float(np.std(r, ddof=1) * np.sqrt(periods))

def sharpe(r, rf: float = 0.0, periods: int | np.integer = TRADING_DAYS, axis: int = -1) -> float:
    """Annualised sharpe. 
    
    Assumes rf is effective annual rate. (Not nominal)
    Assumes returns are sufficiently uncorrelated for sqrt(periods)
    annualisation.
    Assumes constant mean and variance"""
    r = np.asarray(r, np.float64)

    # TODO: Handle invalid axis argument
    
    _validate_periods(periods)
    _validate_returns(r)
    
    if r.ndim == 0 or r.shape[axis] < 2:
        raise ValueError("Must have at least 2 observations")
    
    # convert rf into daily
    rf_period = _annual_to_periodic_rf(rf, periods)
    excess = r - rf_period

    vol = excess.std(ddof=1,axis=axis)
    if np.any(vol < 1e-12):  # We will reject the entire sample if even one batch has low vol
        raise ValueError("Volatility at/near zero")

    result = excess.mean(axis=axis) / vol * np.sqrt(periods)

    return float(result) if result.ndim == 0 else result

def sortino(r, annual_mar = 0.0, periods: int | np.integer = TRADING_DAYS) -> float:
    """Sortino: assume MAR is an annual effective return; periods is 
    the year convention. If there are no returns below the mar (i.e.,
    downside deviation = 0.0), return an inf"""
    r = np.asarray(r, np.float64)
    _validate_periods(periods)
    _validate_returns(r)
    
    if len(r) < 2:
            raise ValueError("Must have at least 2 observations")
    
    if isinstance(annual_mar, (bool, np.bool_)) or not isinstance(annual_mar, Real):
            raise TypeError("annual_mar must be a numeric scalar")
        
    annual_mar = float(annual_mar)
    if not np.isfinite(annual_mar) or annual_mar <= -1.0:
        raise ValueError("annual_mar must be finite and greater than -1")
    
    periodic_mar = np.expm1(np.log1p(annual_mar) / periods) 
    
    excess_return = r.mean() - periodic_mar
    downside_deviation = np.sqrt(np.mean(np.minimum(r - periodic_mar, 0.0) ** 2)) 
    
    if downside_deviation == 0.0 and excess_return != 0.0:
        return float('inf')
    elif downside_deviation == 0.0 and excess_return == 0.0:
        return float(np.nan)  # We will return a nan if 0/0 case.
    
    return excess_return * np.sqrt(periods) / downside_deviation

def drawdown_stats(r):
    """Return a dictionary of max drawdown as a negative fraction, 
    longest underwater duration in bars, and full drawdown series."""
    r = np.asarray(r, np.float64)
    _validate_returns(r)
    
    # if any r < -1.0
    if (r < -1.0).any(): 
        raise ValueError("Return array cannot have a loss exceeding 100%")
    
    wealth = 1.
    running_peak = 1.
    max_drawdown = 0.
    cur_drawdown_duration = 0
    longest_underwater_duration = 0
    drawdown_series = np.zeros(len(r))
    
    for i in range(len(r)):
        wealth *= (1 + r[i])
        
        running_peak = max(running_peak, wealth)
        cur_drawdown = (wealth / running_peak) - 1.
        drawdown_series[i] = cur_drawdown
        max_drawdown = min(max_drawdown, cur_drawdown)
        
        if wealth < running_peak:
            cur_drawdown_duration += 1
        else:
            cur_drawdown_duration = 0
        longest_underwater_duration = max(longest_underwater_duration, cur_drawdown_duration)
        
    return {
        "max_drawdown": max_drawdown,
        "longest_underwater_duration": longest_underwater_duration,
        "drawdown_series": drawdown_series,
    }
    
def vectorised_drawdown_stats(r):
    r = np.asarray(r, np.float64)
    _validate_returns(r)
    
    if (r < -1.0).any(): 
        raise ValueError("Return array cannot have a loss exceeding 100%")
    
    wealth = np.cumprod(1.0 + r)
    
    running_peak = np.maximum.accumulate(np.maximum(1.0, wealth))
    
    drawdowns = wealth / running_peak - 1.0
    max_drawdown = float(min(0.0, np.min(drawdowns)))
    
    underwater = wealth < running_peak
    longest_underwater_duration = _max_consecutive_true(underwater)

    return {
        "max_drawdown": max_drawdown,
        "longest_underwater_duration": longest_underwater_duration,
        "drawdown_series": drawdowns,
    }

def calmar(r, periods: int | np.integer = TRADING_DAYS):  # TODO: consider external cash flows?
    r = np.asarray(r, np.float64)
    _validate_returns(r)
    _validate_periods(periods)

    # CAGR / max_drawdown (negative to make it positive)
    cagr = annualised_return(r, periods)
    max_drawdown = np.abs(vectorised_drawdown_stats(r)['max_drawdown'])

    if max_drawdown == 0.0: # effectively 0
        return float('inf') if cagr != 0.0 else float(np.nan)
    
    return cagr / max_drawdown
         
    
# ============================================================================
# 2. Is the Sharpe real? (inference, not just a point estimate)
# ============================================================================

def sharpe_se(r, rf: float = 0.0, periods: int = 252) -> float:
    """Std error of a PERIODIC (un-annualised) Sharpe (Delta method; Mertens 2002). With
    skew=0, kurt=3 it reduces to the iid result sqrt((1 + SR^2/2)/(n-1)).
    r: periodic returns
    rf: annual risk-free rate
    periods: number of return observations (bars) per year
    """
    # convert and validate returns
    r = np.asarray(r, np.float64)
    
    _validate_returns(r)
    _validate_periods(periods)
    
    if len(r) < 2:
        raise ValueError("Must have at least 2 observations")
    
    vol = r.std(ddof=1)
    if vol < 1e-12:  # numerical safeguard
        raise ValueError("Volatility at/near zero")

    rf_period = _annual_to_periodic_rf(rf, periods)  # remember that periods needs to be validated
    excess = r - rf_period

    # terms
    skew = stats.skew(excess)  # skew and kurtosis unchanged by subtracting rf_period
    if not np.isfinite(skew): raise ValueError("Skew is not finite")
    
    kurtosis = stats.kurtosis(excess, fisher=False)  # We use Pearson, not Fisher kurtosis
    if not np.isfinite(kurtosis): raise ValueError("Kurtosis is not finite")
    
    periodic_sharpe = excess.mean() / vol  # periodic sharpe with 0 rf rate

    # result
    numerator = 1 - skew * periodic_sharpe + ((kurtosis - 1.) / 4) * periodic_sharpe ** 2
    # in the future: clip small negative numbers to 0 (floating point imprecision)
    if numerator < 0: raise ValueError("Negative in square root not allowed")
    
    return float(np.sqrt(numerator / (len(r) - 1)))

def probabilistic_sharpe(r, benchmark_sr = 0.0, rf: float = 0.0, periods = 252):
    """
    P(true periodic Sharpe > benchmark), correcting for sample length,
    skew and fat tails (Bailey & Lopez de Prado).
       
    Estimate the probability/confidence that the true periodic Sharpe 
    exceeds a specified periodic benchmark, using the PSR approximation.

    r: Raw per-period returns.
    rf: Annual effective risk-free rate.
    benchmark_sr: Periodic benchmark Sharpe ratio.
    periods: number of return observations (bars) per year
    """
    r = np.asarray(r, dtype=float)

    if not np.isfinite(benchmark_sr):
        raise ValueError("Benchmark Sharpe must be finite")
    
    se = sharpe_se(r, rf=rf, periods=periods)  # can already handle validation and such

    # no additional validation checks are needed
    rf_period = _annual_to_periodic_rf(rf, periods)
    excess = r - rf_period

    periodic_sr = excess.mean() / excess.std(ddof=1)
    return float(stats.norm.cdf((periodic_sr - benchmark_sr) / se))

def deflated_sharpe(r, sr_trials_var: float, n_trials: int, rf: float = 0.0, periods = 252):
    """
    Deflated Sharpe Ratio (DSR) aims to address the shortcoming that arises
    from selecting the strategy with the best PERIODIC SR out of a sample of strategies.
    r: (raw) PERIODIC returns 
    n_trials: number of trials/strategies
    sr_trials_var: variance of the resulting PERIODIC SRs
    rf: annual risk free rate
    periods: number of return observations (bars) per year

    (Formula assumes independent trials)
    """
    if isinstance(n_trials, bool) or not isinstance(n_trials, (int, np.integer)):
        raise TypeError("n_trials must be an integer")
    
    if n_trials < 2:
        raise ValueError("n_trials must be >= 2")

    if isinstance(sr_trials_var, (bool, np.bool_)) or not isinstance(sr_trials_var, Real):
        raise TypeError("sr_trials_var must be a numeric scalar")

    if not np.isfinite(sr_trials_var) or sr_trials_var < 0:
        raise ValueError("sr_trials_var must be finite and non-negative")

    sr_0 = np.sqrt(sr_trials_var) * ((1 - np.euler_gamma) * stats.norm.ppf(1 - 1/n_trials) + np.euler_gamma * stats.norm.ppf(1 - 1 / (np.e * n_trials)))

    return probabilistic_sharpe(r, benchmark_sr=sr_0, rf=rf, periods=periods)

def bootstrap_sharpe_ci(r, block_size: int = 20, n_boot: int = 2000, alpha: float = 0.05,
                        rf: float = 0.0, periods: int = 252, seed: int = 0):
    """
    Given an observed SR, how uncertain should we be about its value? What range of SR
    is consistent with the data?
    Estimate the sampling distribution empirically (via repeatedly resampling observed returns)
    (Block bootstrapping)
    The sharpe inside is ANNUALIZED sharpe
    (Also assumes the observed 1D return series is sufficiently representative of the process to be studied.

    r: Raw per-period returns. (1D)
    block_size: number of observations to consider as block
    n_boot: number of bootstrapping runs to consider
    alpha: confidence level
    rf: ANNUALIZED risk-free rate
    periods: number of return observations (bars) per year
    seed: random seed
    """

    r = np.asarray(r, np.float64)
    _validate_returns(r, 1)
    if len(r) < 2:
        raise ValueError("At least 2 observations are required")


    # use _validate_periods for n_boot and block_size -> allow the user to input 1
    _validate_periods(block_size)
    if block_size > len(r):
        raise ValueError("block_size cannot exceed number of observations")

    _validate_periods(n_boot)
    if n_boot < 2:
        raise ValueError("n_boot must be at least 2")

    if isinstance(alpha, (bool, np.bool_)) or not isinstance(alpha, Real):
        raise TypeError("alpha must be a numeric scalar")

    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")

    rng = np.random.default_rng(seed)
    n = len(r)
    n_blocks = np.ceil(n / block_size).astype(int)
    block_starts = rng.integers(0, n, size=(n_boot, n_blocks))
    idxs = ((block_starts[:, :, np.newaxis] + np.arange(block_size)) % n).reshape(n_boot, -1)[:, :n]
    boot_returns = r[idxs]  # shape: (n_boot, n)
    srs = sharpe(boot_returns, rf=rf, periods=periods, axis=-1)
    lo, hi = np.quantile(srs, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


# ============================================================================
# 3. CAPM / single-factor regression
# ============================================================================

def capm(asset_returns, market_returns, rf: float = 0.0, periods: int = 252):
    """
    CAPM regression. Accept multi-dimensional asset_returns, but ensure the number of cols matches market returns
    asset_returns: PERIODIC returns of the portfolio(s)
    market_returns: PERIODIC returns of the market (must be 1D)
    rf: ANNUAL risk-free rate
    periods: number of trading observations

    returns a dict with:
    alpha: annualised
    beta:
    r_squared:
    residual_vol:
    n_obs:
    """

    # validation    
    _validate_periods(periods)
    rf_period = _annual_to_periodic_rf(rf, periods)

    asset_returns, market_returns = np.asarray(asset_returns, np.float64), np.asarray(market_returns, np.float64)
    
    _validate_returns(asset_returns)
    _validate_returns(market_returns, 1)

    if market_returns.ndim != 1:
        raise ValueError("Market returns must be a 1D array")
    
    # subtracting rf shouldn't impact the variance
    if np.std(market_returns, ddof=1) < 1e-12:
        raise ValueError("Market has 0 variance, which is unrealistic")
    
    # normalise the asset returns to be (n_assets, n_obs)
    if (asset_returns.ndim == 1):  # convention differs from (n_obs, features)
        asset_returns.reshape(1, -1)
    
    excess_market_returns = market_returns - rf_period
    excess_market_returns_var = np.var(excess_market_returns, ddof=1)
    
    if excess_market_returns_var < 1e-12:
        raise ValueError("Market has 0 variance, which is unrealistic")
    
    excess_asset_returns = asset_returns - rf_period

    # center both arrays along the time axis
    Y = excess_asset_returns - excess_asset_returns.mean(axis=1)   # shape: (n, m)
    x = excess_market_returns - excess_market_returns.mean()         # shape: (n,)

    # compute the (m,) covariance vector via dot product
    cov_with_market = (Y @ x) / (Y.shape[1] - 1) 

    beta = cov_with_market / excess_market_returns_var
    
    periodic_alpha = excess_asset_returns.mean(axis=1) - beta * np.mean(excess_market_returns)
    annual_alpha = periodic_alpha * 252
    
    # predicitons
    predictions = annual_alpha + beta * excess_market_returns
    ss_res = np.sum(excess_market_returns - predictions, axis=1)
    ss_tot = np.sum(excess_market_returns - excess_market_returns.mean(axis=1), axis=1)
    r_squared = 1 - ss_res/ss_tot
    
    residual_vol = np.sqrt(ss_res / (len(excess_market_returns))) * np.sqrt(252)

    return {
        "alpha" : annual_alpha * periods,
        "beta" : beta,
        "r_squared": r_squared,
        "residual_vol" : residual_vol,
        "n_obs" : len(market_returns)
    }

# ============================================================================
# 4. Mean-variance optimisation (and why it misbehaves)
# ============================================================================

# ============================================================================
# 5. Tail risk and volatility targeting
# ============================================================================

# ============================================================================
# 6. Correlation structure
# ============================================================================
def capm(asset_returns, market_returns, rf: float = 0.0, periods: int = 252):
    """
    CAPM regression. Accept multi-dimensional asset_returns, but ensure the number of cols matches market returns
    asset_returns: PERIODIC returns of the portfolio(s)
    market_returns: PERIODIC returns of the market (must be 1D)
    rf: ANNUAL risk-free rate
    periods: number of trading observations

    returns a dict with:
    alpha: annualised
    beta:
    r_squared:
    residual_vol:
    n_obs:
    """

    # validation    
    _validate_periods(periods)
    rf_period = _annual_to_periodic_rf(rf, periods)

    asset_returns, market_returns = np.asarray(asset_returns, np.float64), np.asarray(market_returns, np.float64)
    
    _validate_returns(asset_returns)
    _validate_returns(market_returns, 1)

    if market_returns.ndim != 1:
        raise ValueError("Market returns must be a 1D array")
    
    # subtracting rf shouldn't impact the variance
    if np.std(market_returns, ddof=1) < 1e-12:
        raise ValueError("Market has 0 variance, which is unrealistic")
    
    # normalise the asset returns to be (n_assets, n_obs)
    if (asset_returns.ndim == 1):  # convention differs from (n_obs, features)
        asset_returns.reshape(1, -1)
    
    excess_market_returns = market_returns - rf_period
    excess_market_returns_var = np.var(excess_market_returns, ddof=1)
    
    if excess_market_returns_var < 1e-12:
        raise ValueError("Market has 0 variance, which is unrealistic")
    
    excess_asset_returns = asset_returns - rf_period

    # center both arrays along the time axis
    Y = excess_asset_returns - excess_asset_returns.mean(axis=1)   # shape: (n, m)
    x = excess_market_returns - excess_market_returns.mean()         # shape: (n,)

    # compute the (m,) covariance vector via dot product
    cov_with_market = (Y @ x) / (Y.shape[1] - 1) 

    beta = cov_with_market / excess_market_returns_var
    
    periodic_alpha = excess_asset_returns.mean(axis=1) - beta * np.mean(excess_market_returns)
    annual_alpha = periodic_alpha * 252
    
    # predicitons
    predictions = annual_alpha + beta * excess_market_returns
    ss_res = np.sum(excess_market_returns - predictions, axis=1)
    ss_tot = np.sum(excess_market_returns - excess_market_returns.mean(axis=1), axis=1)
    r_squared = 1 - ss_res/ss_tot
    
    residual_vol = np.sqrt(ss_res / (len(excess_market_returns))) * np.sqrt(252)

    return {
        "alpha" : annual_alpha * periods,
        "beta" : beta,
        "r_squared": r_squared,
        "residual_vol" : residual_vol,
        "n_obs" : len(market_returns)
    }

# ============================================================================
# 4. Mean-variance optimisation (and why it misbehaves)
# ============================================================================

# ============================================================================
# 5. Tail risk and volatility targeting
# ============================================================================

# ============================================================================
# 6. Correlation structure
# ============================================================================
def capm(asset_returns, market_returns, rf: float = 0.0, periods: int = 252):
    """
    CAPM regression. Accept multi-dimensional asset_returns, but ensure the number of cols matches market returns
    asset_returns: PERIODIC returns of the portfolio(s)
    market_returns: PERIODIC returns of the market (must be 1D)
    rf: ANNUAL risk-free rate
    periods: number of trading observations

    returns a dict with:
    alpha: annualised
    beta:
    r_squared:
    residual_vol:
    n_obs:
    """

    # validation    
    _validate_periods(periods)
    rf_period = _annual_to_periodic_rf(rf, periods)

    asset_returns, market_returns = np.asarray(asset_returns, np.float64), np.asarray(market_returns, np.float64)
    
    _validate_returns(asset_returns)
    _validate_returns(market_returns, 1)

    if market_returns.ndim != 1:
        raise ValueError("Market returns must be a 1D array")
    
    # subtracting rf shouldn't impact the variance
    if np.std(market_returns, ddof=1) < 1e-12:
        raise ValueError("Market has 0 variance, which is unrealistic")
    
    # normalise the asset returns to be (n_assets, n_obs)
    if (asset_returns.ndim == 1):  # convention differs from (n_obs, features)
        asset_returns.reshape(1, -1)
    
    excess_market_returns = market_returns - rf_period
    excess_market_returns_var = np.var(excess_market_returns, ddof=1)
    
    if excess_market_returns_var < 1e-12:
        raise ValueError("Market has 0 variance, which is unrealistic")
    
    excess_asset_returns = asset_returns - rf_period

    # center both arrays along the time axis
    Y = excess_asset_returns - excess_asset_returns.mean(axis=1)   # shape: (n, m)
    x = excess_market_returns - excess_market_returns.mean()         # shape: (n,)

    # compute the (m,) covariance vector via dot product
    cov_with_market = (Y @ x) / (Y.shape[1] - 1) 

    beta = cov_with_market / excess_market_returns_var
    
    periodic_alpha = excess_asset_returns.mean(axis=1) - beta * np.mean(excess_market_returns)
    annual_alpha = periodic_alpha * 252
    
    # predicitons
    predictions = annual_alpha + beta * excess_market_returns
    ss_res = np.sum(excess_market_returns - predictions, axis=1)
    ss_tot = np.sum(excess_market_returns - excess_market_returns.mean(axis=1), axis=1)
    r_squared = 1 - ss_res/ss_tot
    
    residual_vol = np.sqrt(ss_res / (len(excess_market_returns))) * np.sqrt(252)

    return {
        "alpha" : annual_alpha * periods,
        "beta" : beta,
        "r_squared": r_squared,
        "residual_vol" : residual_vol,
        "n_obs" : len(market_returns)
    }

# ============================================================================
# 4. Mean-variance optimisation (and why it misbehaves)
# ============================================================================

# ============================================================================
# 5. Tail risk and volatility targeting
# ============================================================================

# ============================================================================
# 6. Correlation structure
# ============================================================================
def capm(asset_returns, market_returns, rf: float = 0.0, periods: int = 252):
    """
    CAPM regression. Accept multi-dimensional asset_returns, but ensure the number of cols matches market returns
    asset_returns: PERIODIC returns of the portfolio(s)
    market_returns: PERIODIC returns of the market (must be 1D)
    rf: ANNUAL risk-free rate
    periods: number of trading observations

    returns a dict with:
    alpha: annualised
    beta:
    r_squared:
    residual_vol:
    n_obs:
    """

    # validation    
    _validate_periods(periods)
    rf_period = _annual_to_periodic_rf(rf, periods)

    asset_returns, market_returns = np.asarray(asset_returns, np.float64), np.asarray(market_returns, np.float64)
    
    _validate_returns(asset_returns)
    _validate_returns(market_returns, 1)

    if market_returns.ndim != 1:
        raise ValueError("Market returns must be a 1D array")
    
    # subtracting rf shouldn't impact the variance
    if np.std(market_returns, ddof=1) < 1e-12:
        raise ValueError("Market has 0 variance, which is unrealistic")
    
    # normalise the asset returns to be (n_assets, n_obs)
    if (asset_returns.ndim == 1):  # convention differs from (n_obs, features)
        asset_returns.reshape(1, -1)
    
    excess_market_returns = market_returns - rf_period
    excess_market_returns_var = np.var(excess_market_returns, ddof=1)
    
    if excess_market_returns_var < 1e-12:
        raise ValueError("Market has 0 variance, which is unrealistic")
    
    excess_asset_returns = asset_returns - rf_period

    # center both arrays along the time axis
    Y = excess_asset_returns - excess_asset_returns.mean(axis=1)   # shape: (n, m)
    x = excess_market_returns - excess_market_returns.mean()         # shape: (n,)

    # compute the (m,) covariance vector via dot product
    cov_with_market = (Y @ x) / (Y.shape[1] - 1) 

    beta = cov_with_market / excess_market_returns_var
    
    periodic_alpha = excess_asset_returns.mean(axis=1) - beta * np.mean(excess_market_returns)
    annual_alpha = periodic_alpha * 252
    
    # predicitons
    predictions = annual_alpha + beta * excess_market_returns
    ss_res = np.sum(excess_market_returns - predictions, axis=1)
    ss_tot = np.sum(excess_market_returns - excess_market_returns.mean(axis=1), axis=1)
    r_squared = 1 - ss_res/ss_tot
    
    residual_vol = np.sqrt(ss_res / (len(excess_market_returns))) * np.sqrt(252)

    return {
        "alpha" : annual_alpha * periods,
        "beta" : beta,
        "r_squared": r_squared,
        "residual_vol" : residual_vol,
        "n_obs" : len(market_returns)
    }

# ============================================================================
# 4. Mean-variance optimisation (and why it misbehaves)
# ============================================================================

# ============================================================================
# 5. Tail risk and volatility targeting
# ============================================================================

# ============================================================================
# 6. Correlation structure
# ============================================================================
def capm(asset_returns, market_returns, rf: float = 0.0, periods: int = 252):
    """
    CAPM regression. Accept multi-dimensional asset_returns, but ensure the number of cols matches market returns
    asset_returns: PERIODIC returns of the portfolio(s)
    market_returns: PERIODIC returns of the market (must be 1D)
    rf: ANNUAL risk-free rate
    periods: number of trading observations

    returns a dict with:
    alpha: annualised
    beta:
    r_squared:
    residual_vol:
    n_obs:
    """

    # validation    
    _validate_periods(periods)
    rf_period = _annual_to_periodic_rf(rf, periods)

    asset_returns, market_returns = np.asarray(asset_returns, np.float64), np.asarray(market_returns, np.float64)
    
    _validate_returns(asset_returns)
    _validate_returns(market_returns, 1)

    if market_returns.ndim != 1:
        raise ValueError("Market returns must be a 1D array")
    
    # subtracting rf shouldn't impact the variance
    if np.std(market_returns, ddof=1) < 1e-12:
        raise ValueError("Market has 0 variance, which is unrealistic")
    
    # normalise the asset returns to be (n_assets, n_obs)
    if (asset_returns.ndim == 1):  # convention differs from (n_obs, features)
        asset_returns.reshape(1, -1)
    
    excess_market_returns = market_returns - rf_period
    excess_market_returns_var = np.var(excess_market_returns, ddof=1)
    
    if excess_market_returns_var < 1e-12:
        raise ValueError("Market has 0 variance, which is unrealistic")
    
    excess_asset_returns = asset_returns - rf_period

    # center both arrays along the time axis
    Y = excess_asset_returns - excess_asset_returns.mean(axis=1)   # shape: (n, m)
    x = excess_market_returns - excess_market_returns.mean()         # shape: (n,)

    # compute the (m,) covariance vector via dot product
    cov_with_market = (Y @ x) / (Y.shape[1] - 1) 

    beta = cov_with_market / excess_market_returns_var
    
    periodic_alpha = excess_asset_returns.mean(axis=1) - beta * np.mean(excess_market_returns)
    annual_alpha = periodic_alpha * 252
    
    # predicitons
    predictions = annual_alpha + beta * excess_market_returns
    ss_res = np.sum(excess_market_returns - predictions, axis=1)
    ss_tot = np.sum(excess_market_returns - excess_market_returns.mean(axis=1), axis=1)
    r_squared = 1 - ss_res/ss_tot
    
    residual_vol = np.sqrt(ss_res / (len(excess_market_returns))) * np.sqrt(252)

    return {
        "alpha" : annual_alpha * periods,
        "beta" : beta,
        "r_squared": r_squared,
        "residual_vol" : residual_vol,
        "n_obs" : len(market_returns)
    }

# ============================================================================
# 4. Mean-variance optimisation (and why it misbehaves)
# ============================================================================

# ============================================================================
# 5. Tail risk and volatility targeting
# ============================================================================

# ============================================================================
# 6. Correlation structure
# ============================================================================
def capm(asset_returns, market_returns, rf: float = 0.0, periods: int = 252):
    """
    CAPM regression. Accept multi-dimensional asset_returns, but ensure the number of cols matches market returns
    asset_returns: PERIODIC returns of the portfolio(s)
    market_returns: PERIODIC returns of the market (must be 1D)
    rf: ANNUAL risk-free rate
    periods: number of trading observations

    returns a dict with:
    alpha: annualised
    beta:
    r_squared:
    residual_vol:
    n_obs:
    """

    # validation    
    _validate_periods(periods)
    rf_period = _annual_to_periodic_rf(rf, periods)

    asset_returns, market_returns = np.asarray(asset_returns, np.float64), np.asarray(market_returns, np.float64)
    
    _validate_returns(asset_returns)
    _validate_returns(market_returns, 1)

    if market_returns.ndim != 1:
        raise ValueError("Market returns must be a 1D array")
    
    # subtracting rf shouldn't impact the variance
    if np.std(market_returns, ddof=1) < 1e-12:
        raise ValueError("Market has 0 variance, which is unrealistic")
    
    # normalise the asset returns to be (n_assets, n_obs)
    if (asset_returns.ndim == 1):  # convention differs from (n_obs, features)
        asset_returns.reshape(1, -1)
    
    excess_market_returns = market_returns - rf_period
    excess_market_returns_var = np.var(excess_market_returns, ddof=1)
    
    if excess_market_returns_var < 1e-12:
        raise ValueError("Market has 0 variance, which is unrealistic")
    
    excess_asset_returns = asset_returns - rf_period

    # center both arrays along the time axis
    Y = excess_asset_returns - excess_asset_returns.mean(axis=1)   # shape: (n, m)
    x = excess_market_returns - excess_market_returns.mean()         # shape: (n,)

    # compute the (m,) covariance vector via dot product
    cov_with_market = (Y @ x) / (Y.shape[1] - 1) 

    beta = cov_with_market / excess_market_returns_var
    
    periodic_alpha = excess_asset_returns.mean(axis=1) - beta * np.mean(excess_market_returns)
    annual_alpha = periodic_alpha * 252
    
    # predicitons
    predictions = annual_alpha + beta * excess_market_returns
    ss_res = np.sum(excess_market_returns - predictions, axis=1)
    ss_tot = np.sum(excess_market_returns - excess_market_returns.mean(axis=1), axis=1)
    r_squared = 1 - ss_res/ss_tot
    
    residual_vol = np.sqrt(ss_res / (len(excess_market_returns))) * np.sqrt(252)

    return {
        "alpha" : annual_alpha * periods,
        "beta" : beta,
        "r_squared": r_squared,
        "residual_vol" : residual_vol,
        "n_obs" : len(market_returns)
    }

# ============================================================================
# 4. Mean-variance optimisation (and why it misbehaves)
# ============================================================================

# ============================================================================
# 5. Tail risk and volatility targeting
# ============================================================================

# ============================================================================
# 6. Correlation structure
# ============================================================================
def capm(asset_returns, market_returns, rf: float = 0.0, periods: int = 252):
    """
    CAPM regression. Accept multi-dimensional asset_returns, but ensure the number of cols matches market returns
    asset_returns: PERIODIC returns of the portfolio(s)
    market_returns: PERIODIC returns of the market (must be 1D)
    rf: ANNUAL risk-free rate
    periods: number of trading observations

    returns a dict with:
    alpha: annualised
    beta:
    r_squared:
    residual_vol:
    n_obs:
    """

    # validation    
    _validate_periods(periods)
    rf_period = _annual_to_periodic_rf(rf, periods)

    asset_returns, market_returns = np.asarray(asset_returns, np.float64), np.asarray(market_returns, np.float64)
    
    _validate_returns(asset_returns)
    _validate_returns(market_returns, 1)

    if market_returns.ndim != 1:
        raise ValueError("Market returns must be a 1D array")
    
    # subtracting rf shouldn't impact the variance
    if np.std(market_returns, ddof=1) < 1e-12:
        raise ValueError("Market has 0 variance, which is unrealistic")
    
    # normalise the asset returns to be (n_assets, n_obs)
    if (asset_returns.ndim == 1):  # convention differs from (n_obs, features)
        asset_returns.reshape(1, -1)
    
    excess_market_returns = market_returns - rf_period
    excess_market_returns_var = np.var(excess_market_returns, ddof=1)
    
    if excess_market_returns_var < 1e-12:
        raise ValueError("Market has 0 variance, which is unrealistic")
    
    excess_asset_returns = asset_returns - rf_period

    # center both arrays along the time axis
    Y = excess_asset_returns - excess_asset_returns.mean(axis=1)   # shape: (n, m)
    x = excess_market_returns - excess_market_returns.mean()         # shape: (n,)

    # compute the (m,) covariance vector via dot product
    cov_with_market = (Y @ x) / (Y.shape[1] - 1) 

    beta = cov_with_market / excess_market_returns_var
    
    periodic_alpha = excess_asset_returns.mean(axis=1) - beta * np.mean(excess_market_returns)
    annual_alpha = periodic_alpha * 252
    
    # predicitons
    predictions = annual_alpha + beta * excess_market_returns
    ss_res = np.sum(excess_market_returns - predictions, axis=1)
    ss_tot = np.sum(excess_market_returns - excess_market_returns.mean(axis=1), axis=1)
    r_squared = 1 - ss_res/ss_tot
    
    residual_vol = np.sqrt(ss_res / (len(excess_market_returns))) * np.sqrt(252)

    return {
        "alpha" : annual_alpha * periods,
        "beta" : beta,
        "r_squared": r_squared,
        "residual_vol" : residual_vol,
        "n_obs" : len(market_returns)
    }

# ============================================================================
# 4. Mean-variance optimisation (and why it misbehaves)
# ============================================================================

# ============================================================================
# 5. Tail risk and volatility targeting
# ============================================================================

# ============================================================================
# 6. Correlation structure
# ============================================================================
def capm(asset_returns, market_returns, rf: float = 0.0, periods: int = 252):
    """
    CAPM regression. Accept multi-dimensional asset_returns, but ensure the number of cols matches market returns
    asset_returns: PERIODIC returns of the portfolio(s)
    market_returns: PERIODIC returns of the market (must be 1D)
    rf: ANNUAL risk-free rate
    periods: number of trading observations

    returns a dict with:
    alpha: annualised (arithmetic annualisation)
    beta:
    r_squared:
    residual_vol:
    n_obs:
    """

    # validation    
    _validate_periods(periods)
    rf_period = _annual_to_periodic_rf(rf, periods)

    asset_returns, market_returns = np.asarray(asset_returns, np.float64), np.asarray(market_returns, np.float64)
    
    _validate_returns(asset_returns)
    _validate_returns(market_returns, 1)

    if market_returns.ndim != 1:
        raise ValueError("Market returns must be a 1D array")
    
    # normalise the asset returns to be (n_assets, n_obs)
    if (asset_returns.ndim == 1):  # convention differs from (n_obs, features)
        asset_returns = asset_returns.reshape(1, -1)
        
    if asset_returns.ndim != 2:
        raise ValueError("Asset returns must be 1D or 2D")

    if asset_returns.shape[1] != market_returns.size:
        raise ValueError("Asset and market returns must have matching observations")

    if market_returns.size < 3:
        raise ValueError("At least 3 observations are required")
    
    excess_market_returns = market_returns - rf_period
    excess_market_returns_var = np.var(excess_market_returns, ddof=1)
    
    if excess_market_returns_var < 1e-12:
        raise ValueError("Market has insufficient variance")
    
    excess_asset_returns = asset_returns - rf_period

    # center both arrays along the time axis
    Y = excess_asset_returns - excess_asset_returns.mean(axis=1)   # shape: (n, m)
    x = excess_market_returns - excess_market_returns.mean()         # shape: (n,)

    # compute the (m,) covariance vector via dot product
    cov_with_market = (Y @ x) / (Y.shape[1] - 1) 

    beta = cov_with_market / excess_market_returns_var
    
    periodic_alpha = excess_asset_returns.mean(axis=1) - beta * np.mean(excess_market_returns)
    annual_alpha = periodic_alpha * periods
    
    # predicitons and r-squared
    predictions = periodic_alpha + beta * excess_market_returns
    ss_res = np.sum((excess_asset_returns - predictions) ** 2, axis=1)
    ss_tot = np.sum((excess_asset_returns - excess_asset_returns.mean(axis=1)) ** 2, axis=1)
    
    r_squared = np.full(ss_tot.shape, np.nan)
    valid = ss_tot > 0
    r_squared[valid] = 1 - ss_res[valid] / ss_tot[valid]
    
    if np.any((r_squared < -1e-10) | (r_squared > 1 + 1e-10)):
        raise ValueError("An R-squared value fell outside of 0 and 1. Please investigate")

    residual_vol = np.sqrt(ss_res / (len(excess_market_returns) - 2)) * np.sqrt(periods)

    return {
        "alpha" : annual_alpha,
        "beta" : beta,
        "r_squared": r_squared,
        "residual_vol" : residual_vol,
        "n_obs" : len(market_returns)
    }

# ============================================================================
# 4. Mean-variance optimisation (and why it misbehaves)
# ============================================================================

# ============================================================================
# 5. Tail risk and volatility targeting
# ============================================================================

# ============================================================================
# 6. Correlation structure
# ============================================================================