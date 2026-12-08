import numpy as np

from testing_and_learning.portfolio_analytics_learning import *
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
    
    
    def test_two_dimensional(self):
        with self.assertRaises(ValueError): 
            annualised_return([[0.01, 0.02]])
    
            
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
    
    def test_two_dimensional(self):
        with self.assertRaises(ValueError): 
            annualised_vol([[0.01, 0.02]])
            
            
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
    
    def test_two_dimensional(self):
        with self.assertRaises(ValueError): 
            sharpe([[0.01, 0.02]])
            
            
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
    
    def test_two_dimensional(self):
        with self.assertRaises(ValueError): 
            sortino([[0.01, 0.02]])
            
            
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
        np.isposinf(calmar([0.01, 0.01, 0.01]))
        
    def test_one_entry(self):  # possible (but not meaningful)
        np.isposinf(calmar([0.05]))
        
    def test_empty(self):
        with self.assertRaises(ValueError): 
            calmar([])
            
    def test_non_finite(self):
        for val in [np.inf, -np.inf, np.nan]:
            with self.subTest(value=val):
                with self.assertRaises(ValueError):
                    calmar([0.01, val])
    
    def test_two_dimensional(self):
        with self.assertRaises(ValueError): 
            calmar([[0.01, 0.02]])
            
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
    