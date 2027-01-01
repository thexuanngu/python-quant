import numpy as np

from portfolio_analytics_learning import *
import unittest

class TestAnnualisedReturn(unittest.TestCase):
    def test_constant_returns(self):
        self.assertAlmostEqual(annualised_return([0.01, 0.01], 2), 0.0201)

    
    def test_mixed_returns(self):
        self.assertAlmostEqual(annualised_return([0.1, -0.1], 2), -0.01)
        
    
    def test_zero_returns(self):
        self.assertAlmostEqual(annualised_return([0., 0.]), 0.)
    
    
    def test_total_loss(self):
            self.assertAlmostEqual(annualised_return([-1., 0.5], 2), -1.)
    
            
    def test_invalid_loss(self):
        with self.assertRaises(ValueError): 
            annualised_return([0.05, -1.01])
        
    
    def test_empty(self):
        with self.assertRaises(ValueError): 
            annualised_return([])
            
    
    def test_non_finite(self):
        with self.assertRaises(ValueError): 
            annualised_return([0.01, np.nan])
    
    
    # def test_two_dimensional(self): TODO: Update these tests
    #     with self.assertRaises(ValueError):
    #         annualised_return([[0.01, 0.02]])
    
            
    def test_infinite_returns(self):
        for val in [np.inf, -np.inf]:
            with self.subTest(value=val):
                with self.assertRaises(ValueError):
                    annualised_return([0.01, val])
    
                    
    def test_invalid_periods(self):
        for periods in [0, -1]:
            with self.subTest(periods=periods):
                with self.assertRaises(ValueError):
                    annualised_return([0.01, 0.02], periods)
                    
                    
    def test_non_integer_periods(self):
        for periods in [252.5, True, "252"]:
            with self.subTest(periods=periods):
                with self.assertRaises((TypeError, ValueError)):
                    annualised_return([0.01, 0.02], periods)


    def test_numpy_integer_periods(self):
        result = annualised_return([0.01, 0.02], np.int64(252))
        self.assertIsInstance(result, float)
    
        
class TestAnnualisedVol(unittest.TestCase):
    def test_daily_returns(self):
        input = [0.01, -0.01, 0.02]
        sample_mean = 0.02 / 3
        sample_variance = sum([(v - sample_mean) ** 2 for v in input]) / (3-1)
        expected_ans = np.sqrt(252 * sample_variance)
        self.assertAlmostEqual(annualised_vol(input), expected_ans)
    
    
    def test_constant_returns(self):
        self.assertAlmostEqual(annualised_vol([0.01, 0.01, 0.01]), 0.)


    def test_one_entry(self):
        with self.assertRaises(ValueError): 
            annualised_vol([0.05])
        
    
    def test_empty(self):
        with self.assertRaises(ValueError): 
            annualised_vol([])
            
    def test_non_finite(self):
        for val in [np.inf, -np.inf, np.nan]:
            with self.subTest(value=val):
                with self.assertRaises(ValueError):
                    annualised_vol([0.01, val])
    
    # def test_two_dimensional(self):
    #     with self.assertRaises(ValueError):
    #         annualised_vol([[0.01, 0.02]])
            
            
    def test_invalid_periods(self):
        for periods in [0, -1]:
            with self.subTest(periods=periods):
                with self.assertRaises(ValueError):
                    annualised_vol([0.01, 0.02], periods)
                    
                    
    def test_non_integer_periods(self):
        for periods in [252.5, True, "252"]:
            with self.subTest(periods=periods):
                with self.assertRaises((TypeError, ValueError)):
                    annualised_vol([0.01, 0.02], periods)


    def test_numpy_integer_periods(self):
        result = annualised_vol([0.01, 0.02], np.int64(252))
        self.assertIsInstance(result, float)
        
class TestSharpe(unittest.TestCase):
    def test_known_values(self):
        returns = [0.009, 0.010, 0.011]
        rf = 0.005
        periods = 252

        sample_mean = np.mean(returns)
        sample_std = np.std(returns, ddof=1)

        daily_rf = (1 + rf) ** (1 / periods) - 1

        expected_ans = (
            (sample_mean - daily_rf) / sample_std
            * np.sqrt(periods)
        )

        self.assertAlmostEqual(
            sharpe(returns, rf=rf, periods=periods),
            expected_ans
        )
    
    def test_constant_returns(self):
        with self.assertRaises(ValueError): 
            sharpe([0.01, 0.01, 0.01])
        

    def test_one_entry(self):
        with self.assertRaises(ValueError): 
            sharpe([0.05])
        
    
    def test_empty(self):
        with self.assertRaises(ValueError): 
            sharpe([])
            
    def test_non_finite(self):
        for val in [np.inf, -np.inf, np.nan]:
            with self.subTest(value=val):
                with self.assertRaises(ValueError):
                    sharpe([0.01, val])
    
    # def test_two_dimensional(self):
    #     with self.assertRaises(ValueError):
    #         sharpe([[0.01, 0.02]])
            
            
    def test_invalid_periods(self):
        for periods in [0, -1]:
            with self.subTest(periods=periods):
                with self.assertRaises(ValueError):
                    sharpe([0.01, 0.02], 0.0, periods)
                    
                    
    def test_non_integer_periods(self):
        for periods in [252.5, True, "252"]:
            with self.subTest(periods=periods):
                with self.assertRaises((TypeError, ValueError)):
                    sharpe([0.01, 0.02], 0.0, periods)


    def test_numpy_integer_periods(self):
        result = sharpe([0.01, 0.02], 0.0, np.int64(252))
        self.assertIsInstance(result, float)
        
        
    def test_non_finite_rf(self):
            for val in [np.inf, -np.inf, np.nan]:
                with self.subTest(value=val):
                    with self.assertRaises(ValueError):
                        sharpe([0.01, 0.01], val)
                        
                        
class TestSortino(unittest.TestCase):
    def test_known_values(self):
        returns = [-0.001, 0.002, 0.004]
        annual_mar = 0.010
        periods = 252

        sample_mean = np.mean(returns)
        daily_mar = np.expm1(np.log1p(annual_mar) / periods)
        sample_dd = np.sqrt((-0.001 - daily_mar) ** 2 / 3)

        expected_ans = (
            (sample_mean - daily_mar) / sample_dd
            * np.sqrt(periods)
        )

        self.assertAlmostEqual(
            sortino(returns, annual_mar, periods=periods),
            expected_ans
        )
        
    
    def test_all_returns_below_mar(self):
        returns = [-0.001, -0.002, -0.004]
        annual_mar = 0.010
        periods = 252

        sample_mean = np.mean(returns)
        daily_mar = np.expm1(np.log1p(annual_mar) / periods)
        sample_dd = np.sqrt(np.mean(np.minimum(returns - daily_mar, 0.0) ** 2)) 

        expected_ans = (
            (sample_mean - daily_mar) / sample_dd
            * np.sqrt(periods)
        )

        self.assertAlmostEqual(
            sortino(returns, annual_mar, periods=periods),
            expected_ans
        )
        
    def test_returns_equal_mar(self):
        mar = np.expm1(np.log1p(0.010) / 252)
        result = sortino([mar, mar, mar], 0.010)
        self.assertTrue(np.isnan(result))
    
    def test_constant_returns(self):
        self.assertAlmostEqual(sortino([0.01, 0.01, 0.01]), float('inf'))
        

    def test_one_entry(self):
        with self.assertRaises(ValueError): 
            sortino([0.05])
        
    
    def test_empty(self):
        with self.assertRaises(ValueError): 
            sortino([])
            
    def test_non_finite(self):
        for val in [np.inf, -np.inf, np.nan]:
            with self.subTest(value=val):
                with self.assertRaises(ValueError):
                    sortino([0.01, val])
    
    # def test_two_dimensional(self):
    #     with self.assertRaises(ValueError):
    #         sortino([[0.01, 0.02]])
            
            
    def test_invalid_periods(self):
        for periods in [0, -1]:
            with self.subTest(periods=periods):
                with self.assertRaises(ValueError):
                    sortino([0.01, 0.02], 0.0, periods)
                    
                    
    def test_non_integer_periods(self):
        for periods in [252.5, True, "252"]:
            with self.subTest(periods=periods):
                with self.assertRaises((TypeError, ValueError)):
                    sortino([0.01, 0.02], 0.0, periods)


    def test_numpy_integer_periods(self):
        result = sortino([0.01, 0.02], 0.0, np.int64(252))
        self.assertIsInstance(result, float)
        
        
    def test_non_finite_mar(self):
            for val in [np.inf, -np.inf, np.nan]:
                with self.subTest(value=val):
                    with self.assertRaises((TypeError, ValueError)):
                        sortino([0.01, 0.01], val)
                        

class TestDrawdownStats(unittest.TestCase):
    def test_known_series(self):
        r = np.array([0.10, -0.05, 0.02, 0.05])
        stats = drawdown_stats(r)

        np.testing.assert_allclose(
            stats["drawdown_series"],
            np.array([0.0, -0.05, -0.031, 0.0]),
        )
        self.assertAlmostEqual(stats["max_drawdown"], -0.05)
        self.assertEqual(stats["longest_underwater_duration"], 2)

    def test_monotonically_increasing_wealth(self):
        r = np.array([0.01, 0.02, 0.03, 0.04])
        stats = drawdown_stats(r)

        np.testing.assert_allclose(stats["drawdown_series"], np.zeros_like(r))
        self.assertEqual(stats["max_drawdown"], 0.0)
        self.assertEqual(stats["longest_underwater_duration"], 0)
        
    def test_vectorised(self):
        r = np.array([0.10, -0.05, 0.02, 0.05])
        drawdowns = drawdown_stats(r)
        vec_results = vectorised_drawdown_stats(r)
        for k, v in drawdowns.items():
            if k == 'drawdown_series':
                np.testing.assert_allclose(v, vec_results[k])
            else:
                self.assertAlmostEqual(v, vec_results[k])
        

    def test_loss_followed_by_full_recovery(self):
        # 1.0 -> 0.8 (-20%) -> 1.0 (recovered) -> 1.1 (+10% new peak)
        r = np.array([-0.20, 0.25, 0.10])
        stats = drawdown_stats(r)

        np.testing.assert_allclose(
            stats["drawdown_series"],
            np.array([-0.20, 0.0, 0.0]),
            atol=1e-12,
        )
        self.assertAlmostEqual(stats["max_drawdown"], -0.20)
        self.assertEqual(stats["longest_underwater_duration"], 1)

    def test_total_loss_return(self):
        r = np.array([0.10, -1.0, 0.50])
        stats = drawdown_stats(r)

        np.testing.assert_allclose(
            stats["drawdown_series"],
            np.array([0.0, -1.0, -1.0]),
        )
        self.assertAlmostEqual(stats["max_drawdown"], -1.0)
        self.assertEqual(stats["longest_underwater_duration"], 2)

    def test_invalid_inputs_raise(self):
        for bad in [
            np.array([]),  # empty
            np.array([[0.01, 0.02]]),  # 2d
            np.array([0.01, np.nan]),  # non-finite
            np.array([0.01, np.inf]),  # non-finite
            np.array([0.01, -1.01]),  # r < -1.0
        ]:
            with self.subTest(bad=bad):
                with self.assertRaises((TypeError, ValueError)):
                    drawdown_stats(bad)

class TestCalmar(unittest.TestCase):
    def test_known_series(self):
        r = np.array([-0.4, 0.2, 0.8])
        self.assertAlmostEqual(0.74, calmar(r, 3))

    def test_known_negative_series(self):
            r = np.array([0.4, -0.2, -0.8])
            self.assertAlmostEqual(-0.776 / (0.84), calmar(r, 3))
        
    def test_zero_returns(self):
        result = calmar([0, 0, 0])
        self.assertTrue(np.isnan(result))
    
    def test_constant_returns(self):
       self.assertTrue(np.isposinf(calmar([0.01, 0.01, 0.01])))
        
    def test_one_entry(self):  # possible (but not meaningful)
        self.assertTrue(np.isposinf(calmar([0.05])))
        
    def test_empty(self):
        with self.assertRaises(ValueError): 
            calmar([])
            
    def test_non_finite(self):
        for val in [np.inf, -np.inf, np.nan]:
            with self.subTest(value=val):
                with self.assertRaises(ValueError):
                    calmar([0.01, val])
    
    # def test_two_dimensional(self):
    #     with self.assertRaises(ValueError):
    #         calmar([[0.01, 0.02]])
            
    def test_invalid_periods(self):
        for periods in [0, -1]:
            with self.subTest(periods=periods):
                with self.assertRaises(ValueError):
                    calmar([0.01, 0.02], periods)
                             
    def test_non_integer_periods(self):
        for periods in [252.5, True, "252"]:
            with self.subTest(periods=periods):
                with self.assertRaises((TypeError, ValueError)):
                    calmar([0.01, 0.02], periods)

    def test_numpy_integer_periods(self):
        result = calmar([0.01, 0.02], np.int64(252))
        self.assertIsInstance(result, float)  

class TestSharpeSE(unittest.TestCase):

    def setUp(self):
        # Six observations: zero skew, Pearson kurtosis exactly 3.
        self.r = np.array([-0.01, 0.0, 0.0, 0.0, 0.0, 0.01])

    def test_gaussian_special_case(self):
        # SR = 0, skew = 0, kurtosis = 3.
        # Therefore SE = sqrt(1 / (n - 1)).
        expected = 1 / np.sqrt(len(self.r) - 1)

        self.assertAlmostEqual(
            sharpe_se(self.r),
            expected,
            places=12
        )

    def test_annual_risk_free_conversion(self):
        rf = 0.05
        periods = 252

        rf_period = np.expm1(np.log1p(rf) / periods)
        excess = self.r - rf_period

        sr = excess.mean() / excess.std(ddof=1)
        expected = np.sqrt(
            (1 + sr**2 / 2) / (len(excess) - 1)
        )

        result = sharpe_se(self.r, rf=rf, periods=periods)

        self.assertAlmostEqual(result, expected, places=12)

    def test_insufficient_observations(self):
        with self.assertRaises(ValueError):
            sharpe_se([0.01])

    def test_zero_volatility(self):
        with self.assertRaises(ValueError):
            sharpe_se([0.01, 0.01, 0.01])

    def test_invalid_returns(self):
        invalid_inputs = [
            [],
            [[0.01, 0.02]],
            [0.01, np.nan],
            [0.01, np.inf]
        ]

        for r in invalid_inputs:
            with self.subTest(r=r):
                with self.assertRaises(ValueError):
                    sharpe_se(r)

    def test_invalid_periods(self):
        for periods in [0, -1, 252.5, True]:
            with self.subTest(periods=periods):
                with self.assertRaises((TypeError, ValueError)):
                    sharpe_se(self.r, periods=periods)


class TestProbabilisticSharpe(unittest.TestCase):

    def setUp(self):
        self.r = np.array([-0.01, 0.0, 0.0, 0.0, 0.0, 0.01])

    def test_zero_sharpe_zero_benchmark(self):
        # Estimated Sharpe = 0, so PSR = Phi(0) = 0.5.
        result = probabilistic_sharpe(self.r, benchmark_sr=0.0)

        self.assertAlmostEqual(result, 0.5, places=12)

    def test_higher_benchmark_reduces_psr(self):
        psr_zero = probabilistic_sharpe(self.r, benchmark_sr=0.0)
        psr_positive = probabilistic_sharpe(self.r, benchmark_sr=0.01)

        self.assertLess(psr_positive, psr_zero)

    def test_psr_uses_sharpe_se(self):
        # Check the composition of the two functions independently.
        sr = self.r.mean() / self.r.std(ddof=1)
        se = sharpe_se(self.r)

        expected = stats.norm.cdf((sr - 0.01) / se)
        result = probabilistic_sharpe(self.r, benchmark_sr=0.01)

        self.assertAlmostEqual(result, expected, places=12)

    def test_non_finite_benchmark(self):
        for benchmark in [np.nan, np.inf, -np.inf]:
            with self.subTest(benchmark=benchmark):
                with self.assertRaises(ValueError):
                    probabilistic_sharpe(self.r, benchmark_sr=benchmark)


class TestDeflatedSharpe(unittest.TestCase):

    def setUp(self):
        # Positive estimated Sharpe, so increasing the selection
        # adjustment should reduce the resulting DSR.
        self.r = np.array([0.01, 0.02, -0.005, 0.015, 0.025, 0.005])

    def test_known_composition(self):
        n_trials = 20
        sr_trials_var = 0.04

        gamma = np.euler_gamma
        expected_benchmark = np.sqrt(sr_trials_var) * (
            (1 - gamma) * stats.norm.ppf(1 - 1 / n_trials)
            + gamma * stats.norm.ppf(1 - 1 / (np.e * n_trials))
        )

        expected = probabilistic_sharpe(
            self.r,
            benchmark_sr=expected_benchmark
        )

        result = deflated_sharpe(
            self.r,
            sr_trials_var=sr_trials_var,
            n_trials=n_trials
        )

        self.assertAlmostEqual(result, expected, places=12)

    def test_more_trials_reduce_dsr(self):
        dsr_10 = deflated_sharpe(
            self.r, sr_trials_var=0.04, n_trials=10
        )
        dsr_100 = deflated_sharpe(
            self.r, sr_trials_var=0.04, n_trials=100
        )

        self.assertLess(dsr_100, dsr_10)

    def test_zero_trial_variance(self):
        # With zero dispersion, the selection-adjusted benchmark is zero.
        expected = probabilistic_sharpe(self.r, benchmark_sr=0.0)

        result = deflated_sharpe(
            self.r, sr_trials_var=0.0, n_trials=20
        )

        self.assertAlmostEqual(result, expected, places=12)

    def test_invalid_n_trials(self):
        for n_trials in [0, 1, -5]:
            with self.subTest(n_trials=n_trials):
                with self.assertRaises(ValueError):
                    deflated_sharpe(
                        self.r, sr_trials_var=0.04, n_trials=n_trials
                    )

        for n_trials in [2.5, True, "20"]:
            with self.subTest(n_trials=n_trials):
                with self.assertRaises(TypeError):
                    deflated_sharpe(
                        self.r, sr_trials_var=0.04, n_trials=n_trials
                    )

    def test_invalid_trial_variance(self):
        for variance in [-0.01, np.nan, np.inf, -np.inf]:
            with self.subTest(variance=variance):
                with self.assertRaises(ValueError):
                    deflated_sharpe(
                        self.r, sr_trials_var=variance, n_trials=20
                    )



class TestBootstrapSharpeCI(unittest.TestCase):

    def setUp(self):
        rng = np.random.default_rng(42)
        self.r = rng.normal(0.0005, 0.01, 1000)

    def test_output_and_ordering(self):
        lo, hi = bootstrap_sharpe_ci(
            self.r, block_size=20, n_boot=500, seed=42
        )

        self.assertIsInstance(lo, float)
        self.assertIsInstance(hi, float)
        self.assertTrue(np.isfinite(lo))
        self.assertTrue(np.isfinite(hi))
        self.assertLessEqual(lo, hi)

    def test_reproducibility(self):
        ci1 = bootstrap_sharpe_ci(self.r, seed=123)
        ci2 = bootstrap_sharpe_ci(self.r, seed=123)

        self.assertEqual(ci1, ci2)

    def test_block_size_one(self):
        lo, hi = bootstrap_sharpe_ci(
            self.r, block_size=1, n_boot=500, seed=42
        )

        self.assertTrue(np.isfinite(lo))
        self.assertTrue(np.isfinite(hi))
        self.assertLessEqual(lo, hi)

    def test_invalid_block_size(self):
        for value in [0, -1, 1.5, True, np.bool_(True)]:
            with self.subTest(block_size=value):
                with self.assertRaises((TypeError, ValueError)):
                    bootstrap_sharpe_ci(self.r, block_size=value)

    def test_invalid_n_boot(self):
        for value in [0, -1, 1, 1.5, True, np.bool_(True)]:
            with self.subTest(n_boot=value):
                with self.assertRaises((TypeError, ValueError)):
                    bootstrap_sharpe_ci(self.r, n_boot=value)

    def test_invalid_alpha(self):
        for value in [0, 1, -0.1, 1.1, True, np.bool_(True)]:
            with self.subTest(alpha=value):
                with self.assertRaises((TypeError, ValueError)):
                    bootstrap_sharpe_ci(self.r, alpha=value)

    def test_block_size_exceeds_sample(self):
        with self.assertRaises(ValueError):
            bootstrap_sharpe_ci(self.r, block_size=len(self.r) + 1)

    def test_invalid_returns(self):
        invalid_inputs = [
            [],
            [0.01],
            [0.01, np.nan, 0.02],
            [0.01, np.inf, 0.02],
            [[0.01, 0.02], [0.03, 0.04]]
        ]

        for r in invalid_inputs:
            with self.subTest(returns=r):
                with self.assertRaises(ValueError):
                    bootstrap_sharpe_ci(r)
import unittest
import numpy as np

# Import capm from your module
# from portfolio_analytics import capm


class TestCAPM(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.periods = 252
        self.n_obs = 500
        self.rf = 0.04

        # Generate market excess returns.
        self.rf_period = np.expm1(np.log1p(self.rf) / self.periods)

        market_excess = self.rng.normal(
            loc=0.0002,
            scale=0.01,
            size=self.n_obs
        )

        self.market_returns = self.rf_period + market_excess

        # Construct residuals orthogonal to the intercept and market factor.
        design = np.column_stack([
            np.ones(self.n_obs),
            market_excess
        ])

        raw_noise = self.rng.normal(size=self.n_obs)

        coefficients = np.linalg.lstsq(
            design, raw_noise, rcond=None
        )[0]

        residuals = raw_noise - design @ coefficients

        # Scale residuals to a known periodic sample volatility.
        target_residual_vol = 0.08 / np.sqrt(self.periods)

        residuals *= (
            target_residual_vol / np.std(residuals, ddof=1)
        )

        self.residuals = residuals
        self.market_excess = market_excess

        # Two assets with known annualised arithmetic alpha and beta.
        self.true_alpha = np.array([0.02, -0.01])
        self.true_beta = np.array([1.4, 0.6])

        periodic_alpha = self.true_alpha / self.periods

        self.asset_excess = (
            periodic_alpha[:, None]
            + self.true_beta[:, None] * market_excess[None, :]
            + np.vstack([
                residuals,
                -0.5 * residuals
            ])
        )

        self.asset_returns = self.rf_period + self.asset_excess

    def test_recovers_known_alpha_and_beta(self):
        """OLS should recover the known parameters when residuals are orthogonal."""

        result = capm(
            self.asset_returns,
            self.market_returns,
            rf=self.rf,
            periods=self.periods
        )

        np.testing.assert_allclose(
            result["alpha"],
            self.true_alpha,
            atol=1e-10
        )

        np.testing.assert_allclose(
            result["beta"],
            self.true_beta,
            atol=1e-10
        )

    def test_output_shapes_for_multiple_assets(self):
        result = capm(
            self.asset_returns,
            self.market_returns,
            rf=self.rf,
            periods=self.periods
        )

        for key in ["alpha", "beta", "r_squared", "residual_vol"]:
            self.assertEqual(result[key].shape, (2,))

        self.assertEqual(result["n_obs"], self.n_obs)

    def test_one_dimensional_and_two_dimensional_inputs_match(self):
        single_asset = self.asset_returns[0]

        result_1d = capm(
            single_asset,
            self.market_returns,
            rf=self.rf,
            periods=self.periods
        )

        result_2d = capm(
            single_asset.reshape(1, -1),
            self.market_returns,
            rf=self.rf,
            periods=self.periods
        )

        for key in ["alpha", "beta", "r_squared", "residual_vol"]:
            np.testing.assert_allclose(
                result_1d[key],
                result_2d[key]
            )

    def test_residual_volatility_calculation(self):
        result = capm(
            self.asset_returns,
            self.market_returns,
            rf=self.rf,
            periods=self.periods
        )

        # Residual volatility uses the regression degrees of freedom:
        # SSE / (n - 2), then annualises by sqrt(periods).
        for i, multiplier in enumerate([1.0, -0.5]):
            expected_residuals = multiplier * self.residuals

            expected = (
                np.sqrt(
                    np.sum(expected_residuals ** 2) / (self.n_obs - 2)
                )
                * np.sqrt(self.periods)
            )

            self.assertAlmostEqual(
                result["residual_vol"][i],
                expected,
                places=10
            )
            
    # TODO: deferred numerical-stability issue and revisit when building a more general regression

    # def test_constant_asset_has_undefined_r_squared(self):
    #     constant_asset = np.full(
    #         self.n_obs,
    #         self.rf_period + 0.001
    #     )

    #     result = capm(
    #         constant_asset,
    #         self.market_returns,
    #         rf=self.rf,
    #         periods=self.periods
    #     )

    #     self.assertTrue(np.isnan(result["r_squared"][0]))
    #     self.assertAlmostEqual(result["beta"][0], 0.0, places=10)

    def test_r_squared_is_within_valid_range(self):
        result = capm(
            self.asset_returns,
            self.market_returns,
            rf=self.rf,
            periods=self.periods
        )

        self.assertTrue(
            np.all(
                (result["r_squared"] >= 0)
                & (result["r_squared"] <= 1)
            )
        )

    def test_rejects_mismatched_observations(self):
        with self.assertRaises(ValueError):
            capm(
                self.asset_returns,
                self.market_returns[:-1],
                rf=self.rf,
                periods=self.periods
            )

    def test_rejects_constant_market_returns(self):
        constant_market = np.full(self.n_obs, self.rf_period)

        with self.assertRaises(ValueError):
            capm(
                self.asset_returns,
                constant_market,
                rf=self.rf,
                periods=self.periods
            )

    def test_rejects_insufficient_observations(self):
        with self.assertRaises(ValueError):
            capm(
                np.array([0.01, 0.02]),
                np.array([0.01, 0.02]),
                periods=self.periods
            )

    def test_rejects_invalid_asset_dimensions(self):
        with self.assertRaises(ValueError):
            capm(
                np.ones((2, 3, 4)),
                self.market_returns[:4],
                periods=self.periods
            )
