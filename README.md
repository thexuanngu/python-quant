# Portfolio Analytics Study Guide — Man Group Junior Quant

> **Purpose:** A portable handover document for any LLM (or human mentor) helping me understand, audit, test, and extend `portfolio_analytics.py` as part of my quantitative research portfolio and preparation for the **Junior Quant – Portfolio Analytics** role at Man Group.
>
> **Last reset:** 19 November 2026  
> **Current study mode:** Restart from the beginning, following the source file's order.  
> **Progress rule:** A function is not complete because I have read an explanation or seen working code. It is complete only when I can derive it, implement it, test it, and defend its limitations.

---

## 1. Instructions for the next LLM

You are my quantitative finance and Python research supervisor. I have an applied mathematics background and have built a single-asset backtest engine. I now want to understand the portfolio analytics layer deeply and turn the work into a credible, reproducible CV project.

### First actions in a new conversation

1. Read this `README.md` completely.
2. Read the current repository version of `portfolio_analytics.py` before discussing any implementation. Treat the source file as authoritative; this README is context, not a substitute for source.
3. Read `ROADMAP.md` and `Man Group Interview Cheat Sheet – Portfolio Analytics (AHL, London).md` if they are available. They contain the wider project plan and role-specific interview material.
4. Check the **Progress tracker** below. Ask me for any missing progress details only if the tracker is ambiguous.
5. Continue from the first function not yet mastered. Do not skip ahead merely because a later topic is more interview-relevant.
6. At the end of every session, give me a short status update that I can paste into this README.

### Teaching protocol — use for every function

Work through one function at a time. Do not dump a textbook chapter or explain all 20 functions in one response.

For each function:

1. **Predict:** Ask me what I think the function should calculate and what edge cases matter. If useful, give a tiny numerical example before revealing the implementation.
2. **Purpose:** Explain the portfolio / investment question the metric answers and how a PM or researcher might use it.
3. **Derive:** Develop the mathematics from first principles. Define notation, units, annualisation, and assumptions.
4. **Inspect:** Walk through the actual source code line by line. Explain Python, NumPy, Pandas, SciPy and sklearn behaviour where relevant.
5. **Audit:** Separate:
   - what the code currently does;
   - what the mathematical formula means;
   - what a production-quality implementation should additionally validate or handle.
6. **Challenge:** Discuss failure modes and market realities: look-ahead, data alignment, costs, turnover, leverage, capacity, estimation error, autocorrelation, fat tails, structural breaks, survivorship and selection bias, as relevant.
7. **Test:** Give a short active knowledge check combining conceptual, numerical/derivation, and implementation questions. Do not reveal solutions before I attempt them.
8. **Assess:** Mark my answers carefully, correct misconceptions, and ask a targeted follow-up if needed.
9. **Rebuild:** Once I understand it, ask me to implement the function from a blank cell/file without copying the reference implementation.
10. **Verify:** Design property-based or edge-case tests. Compare against an independent implementation or hand calculation where possible.
11. **Interview defence:** Ask me to explain the metric, its assumptions, when it misleads, and how I would communicate it to a PM.
12. **Update:** Only then change its status and mastery level in this README.

Do not mistake a passing self-check for production readiness. Do not write code on my behalf before I have had a chance to reason about the problem, unless I explicitly ask for a worked implementation.

### Teaching style

- Be rigorous, direct, and constructive. Assume I can handle mathematical detail.
- Prefer derivation and small examples over memorisation.
- Make me do the arithmetic and explain the assumptions.
- Use vectorised NumPy/Pandas where appropriate, but explain correctness before optimisation.
- Do not invent source details. If the file is unavailable or changed, ask me to provide it.
- Avoid yak-shaving and unrelated theory. Keep the project moving toward a finished, defensible artifact.
- Distinguish a useful research prototype from a production-ready risk system.
- Use interview-style questions and ask me to defend choices as if speaking to a senior quant.

---

## 2. Project context and intended outcome

### What I have built

I have a Python backtest engine that currently works for a **single asset**. The next step is to build a portfolio analytics layer that can evaluate return streams, compare strategies, understand diversification, assess risk, and support risk allocation / deallocation decisions.

The analytics module is intended to be reusable and mostly functional: functions take arrays or Pandas Series/DataFrames and return metrics or weights.

### Why this matters for Man Group

The role description for Junior Quant – Portfolio Analytics describes a team producing quantifiable, transparent and actionable insight across systematic strategies, from individual signals to fund-level outcomes. The work includes analysing large datasets, developing analytics/KPIs, uncovering insights, building reporting tools used by PMs and researchers, and working across the combined AHL/Numeric platform.

Therefore, keep returning to this central question:

> **Which strategies deserve risk capital, how much should they receive, how do they diversify the existing book, and when should allocations change?**

Do not let the project become a collection of disconnected metric functions. The end product should turn research outputs into decisions that a PM can understand and challenge.

### CV-quality deliverable

The goal is a reproducible project that demonstrates:

- sound return and risk measurement;
- statistical inference rather than point-estimate worship;
- understanding of multiple testing and backtest overfitting;
- portfolio construction and estimation-error awareness;
- diversification and effective number of independent bets;
- tail-risk analysis and causal volatility targeting;
- clear, tested Python using NumPy, Pandas, SciPy and scikit-learn;
- robust data handling, reproducibility, documentation and communication;
- awareness of real trading frictions and model limitations.

A polished report, clear README, reproducible commands, tests, and an honest limitations section matter more than an unnecessarily elaborate model.

---

## 3. Research principles / compass

Use the article **“The Only Way to Become a Good Quant”** by Amy Khaldoun as a general compass:

https://akhaldoun.substack.com/p/the-only-way-to-become-a-good-quant

The principles to apply in this project:

1. **Close the research loop:** question / hypothesis → data → method → code → measurement → falsification → decision → communication.
2. **Think critically:** assume a good-looking result may be wrong. Ask what could make a worthless strategy look successful.
3. **Estimate before computing:** form a rough expectation, then calculate and compare.
4. **Apply maths through projects:** learn the mathematics needed to answer the immediate research question; do not disappear into prerequisite study indefinitely.
5. **Understand the market:** costs, execution, capacity, market structure, constraints, and economic rationale matter.
6. **Build without AI sometimes:** I should be able to implement simple core calculations myself and recognise when generated code is wrong.
7. **Reproducibility:** fixed seeds, versioned data, tests, and one-command outputs.
8. **Preserve research history:** maintain a research log and a `mistakes.md` / kill file. Record failed hypotheses and bugs, not only successes.
9. **Out-of-sample means untouched:** once I use hold-out results to change the model, that data is no longer a pristine hold-out.
10. **Attack results:** vary sample periods, add costs, remove the best days, examine regimes, and compare against simple baselines.

The aim is not to implement every fashionable technique. It is to produce reliable evidence and reason well about it.

---

## 4. Source file conventions and audit notes

The current `portfolio_analytics.py` header states:

- returns are **simple per-period returns**;
- `periods` is the number of bars per year (default 252 for daily trading data);
- `rf` is an **annual** rate;
- kurtosis is **non-excess** (normal distribution = 3).

These conventions must be checked against each function's actual implementation. Do not silently assume that every function applies them consistently.

### Known audit questions to investigate as we study the functions

These are prompts for source review, not conclusions that every item is necessarily a bug:

- Does every function validate dimensionality, sample size, finite values, and parameter ranges?
- Are NaNs rejected or silently propagated / dropped?
- Are all annualisation conventions internally consistent?
- Are returns and equity curves distinguished correctly?
- Are cash flows handled correctly when constructing returns from equity?
- Are covariance matrices symmetric and positive semi-definite?
- Are optimisation constraints realistic (long-only, leverage, turnover, concentration)?
- Is covariance shrinkage fitted only on the information available at the decision time?
- Does bootstrap methodology preserve the dependence structure relevant to the data?
- Are regression standard errors robust to heteroskedasticity / autocorrelation where needed?
- Are transaction costs and financing / borrow costs included in portfolio-level results?
- Are any weights or signals accidentally using same-bar or future information?

**Specific item to inspect carefully:** the module-level convention says `rf` is annual, while the `tangency_weights` implementation should be checked to see whether it converts the risk-free rate to the same periodic units as `mu`. Resolve this by deriving the intended units and adding a test; do not patch it blindly.

---

## 5. Progress tracker — function-by-function

### Mastery scale

| Level | Meaning | Evidence required |
|---|---|---|
| 0 | Recognition | I can identify the function's purpose. |
| 1 | Explanation | I can explain inputs, outputs, and intuition without notes. |
| 2 | Derivation | I can derive the formula and state assumptions / units. |
| 3 | Rebuild | I can implement it from a blank file in about 10 minutes and test it. |
| 4 | Defence | I can defend limitations, failure modes, and practical use to a senior quant / PM. |

A function is **complete** only at its target level. Keep the status and evidence current.

**Reset status:** Earlier conversations introduced `annualised_return` and `annualised_vol`, but the associated challenges were not completed. We are deliberately restarting from the beginning. No function is currently signed off as mastered.

| Source order | Function | Status      | Current level | Target | Evidence / next action                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
|---:|---|-------------|--------------:|---:|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 1 | `annualised_return` | FINISHED    |             3 | 3 | Implemented, tested, interview defence, handled boolean/integer distinction for the periods                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| 2 | `annualised_vol` | FINISHED    |             3 | 3 | Independently explained and implemented sample volatility, justified ddof=1, derived annualisation, discussed serial dependence and distinguished standalone from portfolio risk.                                                                                                                                                                                                                                                                                                                                                            |
| 3 | `sharpe` | FINISHED    |             3 | 3 | Independently implemented annual risk-free conversion, periodic excess returns, sample volatility and annualisation.                                                                                                                                                                                                                                                                                                                                                                                                                         |
| 4 | `sortino` | FINISHED    |             3 | 2 | downside deviation, minimum acceptable return (MAR), the different conventions used to calculate downside risk, and denominator choices.                                                                                                                                                                                                                                                                                                                                                                                                     |
| 5 | `drawdown_stats` | FINISHED    |             4 | 4 | Defined wealth index, running high-water mark, drawdown series, and maximum drawdown. Implemented loop-based and vectorised calculations. Defined longest underwater duration as the longest consecutive run below the running peak. Discussed drawdown sign convention, recovery, and total-loss behaviour. Defended drawdown-based deallocation using strategy diagnostics, portfolio context, statistical rarity, and costs of cutting/re-entering. Explained IID versus block bootstrap, block-length trade-offs, and regime limitations. |
| 6 | `calmar` | FINISHED    |             3 | 2 | CAGR / absolute max drawdown; zero drawdown and equity validity.                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| 7 | `sharpe_se` | FINISHED    |             3 | 4 | Sampling uncertainty, skew, kurtosis, periodic vs annual Sharpe. Implemented in code, and strengthened understanding; udnerstand why the delta method relies upon the skew and kurtosis                                                                                                                                                                                                                                                                                                                                                      |
| 8 | `probabilistic_sharpe` | FINISHED    |             3 | 4 | Probability Sharpe exceeds a benchmark; distributional approximation and assumptions. Limitations, and understood the derivation and purpose. PSR uses an IID/asymptotic standard-error approximation. It does not automatically account for serial dependence, volatility clustering, structural breaks or strategy-selection bias.                                                                                                                                                                                                         |
| 9 | `deflated_sharpe` | FINISHED    |             3 | 4 | Expected maximum Sharpe under multiple trials; trial count and dependence. Addresses (under assumption) the selection bias of selecting the best sharpe out of multiple trials, adjusting the sharpe_benchmark accordingly within the PSR                                                                                                                                                                                                                                                                                                    |
| 10 | `bootstrap_sharpe_ci` | FINISHED    |             3 | 3 | Circular block bootstrap, block length, confidence interval interpretation. Update the validator functions (since the same sort of validation checks keep ocurring). Updated various functions to support multi-dimensiona                                                                                                                                                                                                                                                                                                                   |
| 11 | `capm` | IN REVIEW |             3 | 3 | OLS, alpha/beta, excess returns, t-statistics, residual assumptions and alignment.                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| 12 | `min_variance_weights` | NOT STARTED |             0 | 3 | Constrained optimisation vs unconstrained closed form; covariance conditioning.                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| 13 | `tangency_weights` | NOT STARTED |             0 | 3 | Maximum Sharpe portfolio, risk-free units, expected-return estimation error.                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| 14 | `efficient_frontier` | NOT STARTED |             0 | 3 | Two-fund construction, feasible constraints, interpretation of span.                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| 15 | `weight_instability` | NOT STARTED |             0 | 3 | Bootstrap sensitivity, resampling assumptions, shrinkage and optimiser fragility.                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| 16 | `var_cvar_historical` | NOT STARTED |             0 | 3 | Quantile convention, tail losses, finite-sample limitations.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| 17 | `var_cvar_normal` | NOT STARTED |             0 | 3 | Gaussian tail assumptions, parameter estimation and tail misspecification.                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| 18 | `vol_target` | NOT STARTED |             0 | 3 | EWMA volatility, causal lag, leverage caps, turnover and realised targeting error.                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| 19 | `effective_num_bets` | NOT STARTED |             0 | 3 | Eigenvalue entropy, covariance vs correlation input, interpretation.                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| 20 | `avg_pairwise_corr` | NOT STARTED |             0 | 3 | Pairwise estimator, missing data, changing correlations and crisis dependence.                                                                                                                                                                                                                                                                                                                                                                                                                                                               |

### Session log

Append a row after each study session. Keep this short but specific.

| Date       | Function                                                                                                                                                                                                                                                                                                                                                                                                                                               | What I can now do                                                                                                                                                                                                                                | Remaining weakness / next test                                                                                                                                                                                                                                                                                                      |
|------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 2026-11-19 | Reset / orientation                                                                                                                                                                                                                                                                                                                                                                                                                                    | Re-establishing the study protocol and source-order progression.                                                                                                                                                                                 | Begin `annualised_return` from first principles.                                                                                                                                                                                                                                                                                    |
| 2026-11-19 | Reviewed `annualised_return`                                                                                                                                                                                                                                                                                                                                                                                                                           | Derive, implement, defend, and validate the function implementatio.                                                                                                                                                                              | Begin `annualised_vol` from first principles.                                                                                                                                                                                                                                                                                       |
| 2026-11-20 | Reviewed `annualised_vol`                                                                                                                                                                                                                                                                                                                                                                                                                              | Validation and unit-test suite supplied; compounding-specific validation separated from generic return validation.                                                                                                                               | Volatility is not a complete risk measure; negative skewness concerns tail asymmetry; standalone volatility does not capture covariance or crisis diversification.                                                                                                                                                                  |
| 2026-11-23 | Reviewed `sharpe` and corrected some misconceptions: Effective versus nominal annual rates; square-root-of-time assumptions; positive autocorrelation causes conventional Sharpe annualisation to overstate the ratio.                                                                                                                                                                                                                                 | Full test suite passes, including known values and validation cases.                                                                                                                                                                             | Sharpe is a point estimate and does not adequately describe tail risk, portfolio correlation or statistical uncertainty.                                                                                                                                                                                                            |
| 2026-11-29 | Reviewed `sortino`: Effective versus nominal annual rates; square-root-of-time assumptions; confidently know how to convert from daily to annual rate, understand sortino.                                                                                                                                                                                                                                                                             | Full test suite passes, including known values and validation cases.                                                                                                                                                                             | Sortino is another point estimate and does not adequately describe downside risk, portfolio correlation or statistical uncertainty.                                                                                                                                                                                                 |
| 2026-11-30 | Reviewed `drawdown_stats`: A negative return is not necessarily a drawdown; positive returns can occur underwater. Historical maximum drawdown is not a hard risk limit. Bootstrap percentiles are conditional on the data, resampling scheme, and horizon.                                                                                                                                                                                            | Longer blocks mainly trade off dependence preservation against fewer effective blocks and reduced resampling diversity; computational cost is not the central issue.                                                                             | Return to drawdown Monte Carlo / deallocation lab for deeper Level 4 work.                                                                                                                                                                                                                                                          |
| 2026-12-29 | Reviewed `sharpe_se` and began looking into `probablistic_sharpe`                                                                                                                                                                                                                                                                                                                                                                                      | Can explain the purpose of `sharpe_se` and implement it. Dissected the assumptions and validations required for the function to work. PSR: a model-based, one-sided probability/confidence measure (derived from estimated sampling dist. of SR) | Continue reviewing `probabilistic_sharpe` and `deflated_sharpe`; defend the `sharpe_se` estimator under dependence, non-stationarity and noisy higher-moment estimates. Understand PSR's purpose and distinction from future profitability (i.e., no guarantee). PSR limitation that motivates DSR -> no selection bias mitigation. |
| 2026-12-30 | Reviewed and implemented `deflated_sharpe`, and began looking at `bootstrap_sharpe_ci`.                                                                                                                                                                                                                                                                                                                                                                | Implement and explain the rationale behind `deflated_sharpe`, including what the role of trial Sharpe variance is and the difference between `n_trials` and the `len(r)`                                                                         | Become more comfortable in justifying the impact of correlated trials would have on `deflated_sharpe`                                                                                                                                                                                                                               |
| 2026-12-31 | Reviewed and implemented `bootstrap_sharpe_ci`, now looking to CAPM. Completed circular moving-block bootstrap confidence intervals for annualised Sharpe. Implemented vectorised bootstrap sampling, circular block indexing, parameter validation and reproducibility. Added unittest coverage for output validity, ordering, reproducibility, boundary cases and invalid inputs. Reviewed stationarity, block-length and annualisation limitations. | Understand and implement the `bootstrap_sharpe_ci` with the circular bootstrapping. Understand the block-length tradeoff, fancy NumPy indexing and now `sharpe` support multi-dimensional.                                                       | Remember that for `boostrap_sharpe_ci`, bootstrap replications quantify uncertainty under a resampling scheme; they don't establish that the resampling scheme accurately represents the market-generating process                                                                                                                                                                                                                                                                                            |
| 2027-1-1 | Reviewed and implemented `capm`. Tests / implementation completed: Core synthetic regression and validation tests designed. | Understand and implement the `bootstrap_sharpe_ci` with the circular bootstrapping. Understand the block-length tradeoff, fancy NumPy indexing and now `sharpe` support multi-dimensional.                                                       | Numerically robust detection of effectively constant asset returns. Be more mindful with vectorization calculations. Begin `min_variance_weights` from first principles.                                                                                                                                                                                                                                                                                         |


---

## 6. Suggested sequence for each function

The function order above follows the source file. The wider project roadmap may prioritise some topics differently for interview preparation (notably drawdowns, Sharpe inference, diversification, tail risk and deallocation). Preserve both:

- **Learning sequence:** follow the source file so I understand the module coherently.
- **Project / interview sequence:** use `ROADMAP.md` to decide which concepts should next become portfolio-level research artifacts.

When a function naturally connects to a higher-priority project topic, explain the connection without derailing the current function.

### Important cross-cutting connections

- `drawdown_stats` ↔ drawdown Monte Carlo, deallocation, Type I / Type II errors.
- `sharpe_se`, `probabilistic_sharpe`, `deflated_sharpe` ↔ parameter grids, multiple testing, pure-noise backtests.
- `effective_num_bets`, `avg_pairwise_corr` ↔ strategy return matrix, clustering, incremental Sharpe.
- `min_variance_weights`, `tangency_weights`, `weight_instability` ↔ shrinkage, constraints, out-of-sample allocation, risk contributions.
- `var_cvar_*`, `vol_target` ↔ fat tails, risk limits, causal exposure scaling.
- `capm` ↔ benchmark-relative performance and factor exposure.

---

## 7. Required tests and engineering standards

For each function, consider:

### Numerical tests
- Tiny hand-computable examples.
- Known reference values / independent implementation.
- Extreme cases (all zeros, constant returns, perfect correlation, one asset, etc.).
- Dimensionality and invalid parameter tests.
- NaN / infinity policy.
- Numerical stability and singular / near-singular matrices.

### Properties / invariants
Examples (adapt to the function's exact definition):

- Cumulative wealth from simple returns equals the product of gross returns.
- Volatility is non-negative.
- A drawdown series is non-positive when defined relative to a running peak.
- Maximum drawdown is no greater than zero.
- Portfolio weights sum to one when that is the stated constraint.
- Covariance-based portfolio variance is non-negative for a valid PSD covariance matrix.
- Component risk contributions sum to portfolio volatility under the standard Euler decomposition.
- Effective number of bets is between 1 and the number of assets for a valid non-degenerate PSD matrix.
- A causal volatility-targeting implementation does not use the contemporaneous return to determine that bar's leverage.

### Code quality
- Clear input contracts and type expectations.
- Avoid silent NaN handling.
- Use stable linear algebra (`solve` rather than explicitly forming an inverse where appropriate).
- Avoid unnecessary Python loops over observations when vectorisation is clear; loops over bootstrap replications may be acceptable.
- Reproducible random number generation (`np.random.default_rng(seed)`).
- Tests should fail on deliberately broken code (negative controls).
- Document units, annualisation, sign conventions, and data frequency.
- Profile before optimising.

---

## 8. Wider project roadmap

The attached `ROADMAP.md` is the detailed source of truth for the larger project. Keep it in sync rather than duplicating every task here.

Its tracks are:

- **A — Engine you can trust:** accounting correctness, tests, warm-up handling, cached data, benchmark row, clean imports.
- **B — Research hygiene:** parameter grid, Sharpe inference / DSR, untouched hold-out, cost and lag sensitivity, trade inspection, reproducible write-up.
- **C — Portfolio layer:** multiple strategies and asset classes, aligned return matrix, correlation / effective N, clustering, risk allocation and contributions, incremental Sharpe, PM tearsheet.
- **D — Deallocation lab:** drawdown Monte Carlo, analytical approximations, deallocation / re-entry simulation, decay detection, Bayesian evidence, decision memo.
- **E — Understand `portfolio_analytics.py`:** this README's function tracker.
- **F — Live-coding readiness:** timed, narrated Python drills and a full mock interview.

The key strategic direction is to move from a single-asset backtest engine toward **many strategy return streams**. The team is concerned with the portfolio consequences of those streams, not simply whether one strategy has a high backtested Sharpe.

Do not add engine features just because they are interesting. Finish the trust gap, then build the multi-strategy analytics and deallocation work.

---

## 9. Interview answer framework

For a quantitative question, structure the answer as:

1. **Question:** What decision are we trying to support?
2. **Definition:** What exactly is being measured?
3. **Derivation:** What formula and assumptions produce it?
4. **Evidence:** What does the data say, with uncertainty?
5. **Robustness:** What happens under alternative windows, regimes, costs, benchmarks and model assumptions?
6. **Decision:** What would you recommend, and how much confidence do you have?
7. **Caveat:** What could invalidate the conclusion?

For live coding:

1. Restate the problem.
2. Ask one or two clarifying questions.
3. Write down inputs, outputs, assumptions and units.
4. Hand-calculate a tiny example.
5. Write the plain correct implementation first.
6. Test on the tiny example and an edge case.
7. Vectorise / optimise only after correctness.
8. State limitations and invite interviewer direction.

Never silently guess. Say “I'd check” and demonstrate the check.

---

## 10. How to update this README after a session

At the end of each session, the assistant should provide a compact update in this format:

```text
README progress update
- Function:
- Status: NOT STARTED / IN PROGRESS / MASTERED
- New mastery level (0–4):
- Evidence achieved:
- Misconceptions corrected:
- Tests / implementation completed:
- Next action:
```

Only mark a function `MASTERED` when the target level is reached. Then update:

1. The function's row in Section 5.
2. The session log.
3. Any relevant open audit question or roadmap checkbox.

If editing the file directly, preserve the rest of the README and do not mark work complete without evidence.

---

## 11. Files to keep alongside this README

Recommended repository structure (adapt to the actual repo; do not create folders unnecessarily):

```text
project/
├── README.md                         # this portable LLM handover / study guide
├── ROADMAP.md                        # end-to-end project scoreboard and milestones
├── portfolio_analytics.py            # reference analytics implementation
├── test_portfolio_analytics.py       # independent unit / property tests
├── mistakes.md                       # bugs, failed hypotheses, kill file
├── research_log.md                   # dated, append-only experiment record
├── data/                              # cached, versioned or documented inputs
└── reports/                           # reproducible tearsheets and write-ups
```

Do not assume this exact structure exists. Inspect the repository first.
