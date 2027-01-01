# 09/11/2026 (MM/DD/YYYY)
I have been inspired by this substack article to start working on my Python quantitative finance skills. In particular, given I'm kind of in a builder-y mood (with my C++ LOB that I'm slowly building out), this is a perfect opportunity to be greedy and do both.

While on the train home, I had a vision of what I wanted the back-testing engine to comprise of: 3 main 'input modules' (strategy, data, trade dynamics (like fees)) and 2 'output modules' (i.e., backtest results and visualization).

I'm pretty sure those will serve me well.
- SMA -> Simple Moving Average

# 09/21/2026
- `interfaces.py` enforces a standard structure for components
- Preallocating `_equity` in `portfolioModule.py` is efficient
- Frozen data class for `BacktestConfig` keeps configurations immutable and reproducible

I've asked both Gemini and Claude to help me with developing this backtest engine, and lowkey Claude is a lot more 'hands-on' compared to Gemini. What I will do is I will go through Gemini's comments first before Claude's. I need to actually resist the temptation to lazily copy-paste their responses. I need to read, internalize, then actually write the code myself.

I know people will go into a 'the age of AI' spiel, but I still believe that you don't truly understand something until you code it.

The 'Core Milestones' to complete are:
1. Implementing the event loop (a `run` method)
2. Building a Concrete Strategy 
3. Local Data Ingestion
4. Connect Execution and Portfolio

Afterwards, the next steps and 'core intuitions' are:
- Coding intuition (vectorization vs. Iteration)
- Financial Intuition (Market Friction)
- Math Intuition (Performance Metrics, Statistical Modeling)
- Data Integrity (Data Science)

- Then, determine whether there are specific performance metrics or technical indicators I want to implement in my very first strategy subclass

# 09/22/2026

Onto reviewing and understanding what Claude doesn't like with my current structures:
- Many bugs with the scaffold of my classes

I'll need to review all of the 'scaffolding' changes that Claude had provided, but I realize that this might have defeated the point: I'm supposed to be the one to wrangle with the scaffolding. I might play around later, look at it, before working on the next steps:
1. Implementing `DataSource.preprocess_data` and `DataModule.data_load` 
2. Write one `SMACrossover(Strategy)` subclass
3. Write the event loop in `BacktestEngine.run()`

# 09/24/2026

It is late, and the 'big' picture in my mind is cloudy--over the weekend I'll come back to this and start with fleshing out the `DataModule` methods.

# 09/25/2026
Watching a video on algorithmic trading to refresh and actually hear how 'algorithmic' trading is meant to be conducted. I think this video will be a good compliment to this substack: https://akhaldoun.substack.com/p/the-only-way-to-become-a-good-quant

- Statistical Edge: $\mathbb E [X]$

I have the scaffold in place, now I'm going to map it out on my iPad

# 09/26/2026
A ROUGH version of a Simple Moving Average (SMA) strategy and SMACrossover are now in place.
- SMACrossover works by considering SMAs of two different window lengths. 
    - If the short-term (`fastWindow`) rises above the long-term (`slowWindow`), then the momentum is positive (and vice versa) -> The crossover is when the 
    - The crossover is when the relationship changes: i.e., if momentum is positive, but the short period SMA dips below the long period SMA -> Indication to BUY (as you would expect the price to go back up)

# 10/08/2026
- An event-driven loop is important for trading strategies that are 'state-dependent', but if the strategy is based on a simple moving average, then doing a vectorized precomputation is more efficient

# 10/22/2026
- QuantGuild is going to be my new 'brainrot' (but in reality it's going to be useful ideas and notes for my project here). I need a MVP, and right now, I'll focus on making my more technical notes on my Notion. That being said some useful concepts that I learned from his portfolio construction video was volatility drag (i.e., the $1/2\sigma^2$ from Ito), diversification (duh), Max drawdown, and physical decorrelation. There's (of course) different types of risk, and the goal of portfolio construction/management is to "hold out and survive" to let the compounding do the growth for us; there isn't a lottery ticket strategy that can produce astronomical returns without catastrophic risks—"there is no free lunch"

# 11/9/2026
- Back on the portfolio grind—this time with an increased willingness to adopt AI. I would argue that it could detract from my learning, but I have to be intentional in implementing it as a tool and, importantly, learning how to debug. This will likely help prepare me more closely for the type of work I will inevitably be conducting.

# 13/9/2026
A MVP has been produced. Problem is now I want to be able to extract insights from it. On top of understanding the functions inside `portfolio_analytics.py` I also need to
- [ ]  Implement a margin model

# 14/9/2026
- Again, I need to become more intentional of how I incorporate AI into my workflow. Next step—finish some more of the implementation bugs from earlier, then slowly go through my code once more to ensure everything works. Afterwards, follow the roadmap and continue making progress there. There's been a few mantras I needed to follow, but for every function, I should
1. Predict what's going to happen
2. Run the method
3. Explain it line by line WITHOUT looking
4. Break an assumption and state what should happen
5. Write a property test

The remaining gaps (in order):
1. Correctness and risk: margin and ruin; leverage drift; borrow costs and dividends
2. Validation: a benchmark, a trade log, a holdout/walk-forward (walk forward validation), a deflated sharpe over trials
3. Realism: next-open fills, spread plus impact using adv, and a capacity curve
4. Strucutre: a multi-asset portfolio layer, caches data, logged configs

Checkable Exit List (Part 1.)
[ ] Margin guard in, with all 20 tests green
[ ] Buy-and-hold benchmark row beside every strategy
[ ] The grid saved as a table, with trade counts and a ruined flag
[ ] A Sharpe error bar and a deflated Sharpe over the grid
[ ] A holdout period you look at once
[ ] Cost sensitivity (0 / 1 / 5 / 10 bps) and lag sensitivity (1 / 2 / 3 bars)
[ ] Best and worst 10 trades read by hand, from the trade log
[ ] One page covering the hypothesis, simplifications, findings and your strongest attack on your own result, using your existing log files

# 19/11/2026

VWAP: Volume Weighted Average Price -> $VWAP=\frac{\sum_i P_i V_i}{\sum_i V_i}$

I've already finished v1 of my backtest engine. It works for just yfinance and 1 ticker. Now, I'm learning about the strategy/intuition part of it

For a strategy report, you would probably want to report:
1. Sample length (the longer the more reliable)
2. Sample dates/period (i.e., was performance in one particular regime)
3. Cumulative return
4. Annualised volatility
5. Max drawdown
6. Transaction cost and fees
7. Serial correlation
8. Capacity (how much can I actually invest into this strategy before it starts moving the markets)

3 Key Questions to ask oneself:
1. Is this strategy attractive?
2. Can I trust the evidence? (regime robustness, autocorrelation, multiple testing)
3. Does it improve my portfolio? (correlation, marginal risk contribution, drawdown diversification, tail dependence)

Important considerations for deciding on a strategy
| Dimension | What I'd investigate | Why it matters |
|---|---|---|
|Distribution shape|	Skewness and kurtosis|	Detect asymmetry and unusually heavy tails|
|Drawdown	|Maximum drawdown, duration, recovery time, time underwater|	Understand the investor's actual experience of losses|
|Statistical reliability|	Sample size and sample period	|Determine whether the estimate is meaningful and representative|
|Diversification|	Correlation, marginal contribution to portfolio risk|	Determine whether the strategy improves the existing portfolio|
|Tail risk|	Historical VaR and CVaR|	Quantify losses in adverse scenarios
|Serial dependence|	Return autocorrelation	|Understand persistence and whether conventional annualisation is valid
|Robustness|	Out-of-sample performance, multiple testing, sensitivity analysis|Establish whether the apparent performance is genuine
|Leverage|	Leverage, margine requirements, risk of forced liquidation|	Is it possible to hold the strategy through its worst period?|

Additional metrics to consider before allocating to a strategy:
expected return, covariance estimation uncertainty, liquidity, leverage, capacity and whether the correlation is stable.

In practice, I'd want to see both historical and stressed covariance estimates before relying heavily on diversification.

# 28/12/2026
To compute the SE of Sharpe, we need to use the (alternative) form of the delta method. 

Sharpe SE assumptions:
1. IID Observations (no serial dependence)
2. Stable distributions (structural breaks will mess up estimates)
3. Finite fourth moment (formula depends on it)
4. Adequate sample size (delta-method is asymptotic)
5. Reliable skew/kurtosis estimates (higher moments are noisy, esp. with small samples)

Feel more comfortable interchanging between theoretical quantities and their respective estimators

# 30/12/2026
- PSR: How strong is the evidence that this strategy's Sharpe exceeds a given benchmark?
- DSR: How strong is the evidence after accounting for the fact that we selected the strategy from many trials -> It is an adjustment under assumptions
- Financial returns often exhibit: Regime changes, volatility clustering, serial dependence
- In bootstrap resampling, sampling with replacement avoids the sample being essentially a permutation of the original data, instead allowing the samples to have different statistics (like mean, skew, variance etc.). Since we're still sampling from the same distribution, this should still give us some more insight.
    - For financial returns, IID resampling would destroy the 'temporal dependence structure' of the data
    - Reminder that the autocorrelation is more pronounced in squared/absolute returns
    - Increasing block length:
        - Preserves longer stretches of temporal dependence.
        - Reduces the number of effectively independent blocks in each resample.
        - Can increase the variability of the bootstrap estimate.
        - Makes the result more sensitive to which historical regimes and blocks happen to be sampled.
    - With blocks that are too short, we destroy meaningful dependence. With blocks that are too long, we have relatively few blocks to recombine, and the bootstrap distribution may be poorly estimated.

# 31/12/2026
|       Choice | What it controls	|                                                  Main limitation | 
|-------------:|---:|-----------------------------------------------------------------:|
|`block_size`	 | How much local dependence is retained	|Too short loses dependence; too long reduces resampling diversity | 
|      `n_boot`	 | Monte Carlo precision of estimated quantiles	|                   More samples cannot fix a bad resampling model | 
|       `alpha`	 | Width/confidence level of the interval	|                    Extreme quantiles are less reliably estimated | 

# 1/1/2027
- CAPM $\alpha$: The average excess return UNexplained by the market captured by the model
    - Doesn't necessarily represent skill: could be luck, omitted risk factors, data mining, or estimation error
- CAPM $\beta$: Sensitivity of the strategy to the market
- CAPM $\epsilon$: Regression residual (unexplained part of the model)
- Systematic risk: exposure to market movements (beta)
- Idiosyncratic risk: return variation unexplained by market factors (residual variance)


