# Dissecting `portfolio_analytics.py`

Goals: 
1. Understand the mathematics
2. Understand the implementation
3. Develop investment judgement

## Annualised Return
1. $R_{ann} = \left(\prod_{i=1}^{n} (1 + r_n) \right)^{P/n} - 1$
    - The prod term is the cumulative growth factor
    - Assumption: growth factor persists (annulization)
    - **Annualisation**: converts a realised periodic growth rate into an annual equivalent
2.
3. Accounts for changing capital base

## Annualised Vol
1. $\sigma_{ann} = \sqrt{252}\sigma_{daily}$
    - Assumption: 252 trading days in a year, zero autocovariance/correlation, constant daily volatility (i.e., each return is pulled from the same distribution)
    - $\operatorname{Var}(R_P)=\sum_{t=1}^{P}\operatorname{Var}(r_t)+2\sum_{i<j}\operatorname{Cov}(r_i,r_j) = P\operatorname{Var}(r_1)$
        - If there is autocorrelation -> the estimator becomes less accurate
2. 
3. 