"""Independent checks of the compensator, optimizer and cluster sampler."""

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.optimize import approx_fprime

from model import MAX_ETA, RATE_FLOOR, Model, _objective, features, fit, simulate


class LikelihoodTest(unittest.TestCase):
    """Check the O(N) implementation against small hand-computable examples."""

    def test_recursion_and_compensator_against_pairwise_sums(self):
        times = np.array([0.13, 0.72, 0.721, 2.0, 2.05, 3.95])
        model = Model([0.2, 0.75], 0.61, 3.0, 4.0)

        def integral(t):
            background = 0.2 * min(t, 2) + 0.75 * max(0, t - 2)
            lags = t - times[times < t]
            return background + model.eta * (1 - np.exp(-model.beta * lags)).sum()

        def intensity(t):
            base = 0.2 if t < 2 else 0.75
            lags = t - times[times < t]
            return base + model.eta * model.beta * np.exp(-model.beta * lags).sum()

        expected = sum(np.log(intensity(t)) for t in times) - integral(4.0)
        score, gaps = model.evaluate(times)
        self.assertAlmostEqual(score, expected)
        assert_allclose(gaps, np.diff([integral(t) for t in [0.0, *times]]))

    def test_no_self_jump_and_correct_right_censoring(self):
        score, gaps = Model([2], 0.5, 4, 1).evaluate([0.99])
        self.assertAlmostEqual(score, np.log(2) - 2 - 0.5 * (1 - np.exp(-0.04)))
        assert_allclose(gaps, [1.98])

    def test_poisson_bin_boundaries_and_empty_bin_crossing(self):
        score, gaps = Model([1, 2, 3], 0.0, 12, 6).evaluate([0.5, 4.0, 4.5])
        self.assertAlmostEqual(score, 2 * np.log(3) - 12)
        assert_allclose(gaps, [0.5, 5.5, 1.5])

    def test_empty_session(self):
        score, gaps = Model([1, 3], 0.8, 2, 4).evaluate([])
        self.assertEqual(score, -8.0)
        self.assertEqual(gaps.size, 0)

    def test_impossible_event(self):
        score, _ = Model([0, 1], 0.3, 2, 4).evaluate([0.4])
        self.assertEqual(score, -np.inf)

    def test_reject_invalid_or_ambiguous_events(self):
        for bad in ([-1], [1, 1], [2, 1], [4], [np.nan], [np.inf], [[1.0]]):
            with self.subTest(times=bad), self.assertRaises(ValueError):
                features(bad, 4.0, 2, 1.0)

    def test_parameter_validation(self):
        for kwargs in (
            {"mu": []},
            {"mu": [-1]},
            {"mu": [[1]]},
            {"mu": [np.nan]},
            {"eta": -0.1},
            {"eta": 1.0},
            {"beta": 0.0},
            {"duration": np.inf},
        ):
            params = dict(mu=[1.0], eta=0.5, beta=1.0, duration=5.0)
            with self.subTest(params=kwargs), self.assertRaises(ValueError):
                Model(**(params | kwargs))


class EstimationTest(unittest.TestCase):
    """Verify derivatives, session handling and parameter recovery."""

    def test_analytic_gradient_matches_finite_differences(self):
        t = [0.02, 0.3, 2.7, 2.9, 3.3, 3.4, 3.8]
        k, h, area = features(t, 4.0, 2, 1.7)
        rates = np.array([1.0, 2.5])
        x = np.array([0.6, 0.72, 0.32])
        args = (rates, 2.0, k, h, area)
        value, grad = _objective(x, *args)
        numerical = approx_fprime(x, lambda p: _objective(p, *args)[0], 1e-7)
        assert_allclose(grad, numerical, atol=2e-6)
        score, _ = Model(rates * x[:-1], x[-1], 1.7, 4.0).evaluate(t)
        self.assertAlmostEqual(value, -score)

    def test_poisson_estimates_include_empty_session(self):
        model = fit([[0.2, 1.0, 1.5], []], 2, bins=2, grid=())
        self.assertEqual(model.eta, 0)
        assert_allclose(model.mu, [0.5, 1.0])

    def test_no_overnight_excitation(self):
        # One event per day: no previous arrival can raise its intensity.
        model = fit([[0.999], [0.001]] * 8, 1.0, bins=1, grid=[1, 10])
        self.assertAlmostEqual(model.eta, 0)
        assert_allclose(model.mu, [1.0], atol=1e-5)

    def test_zero_event_training_and_unseen_bins(self):
        for grid in [(), (1.0,)]:
            with self.subTest(grid=grid):
                model = fit([[], []], 2.0, 2, grid)
                assert_allclose(model.mu, [RATE_FLOOR] * 2)
                self.assertEqual(model.eta, 0)
                model = fit([[0.1, 0.2]], 2.0, 2, grid)
                self.assertTrue(np.isfinite(model.evaluate([1.5])[0]))
                self.assertLessEqual(model.eta, MAX_ETA)

    def test_invalid_fit_settings(self):
        for args in (
            ([], 1, 1, ()),
            ([[]], 0, 1, ()),
            ([[]], 1, 0, ()),
            ([[]], 1, 1, [0]),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                fit(*args)

    def test_cluster_sampler_is_reproducible_and_truncated(self):
        model = Model([1.0, 0.5], 0.6, 2.0, 30.0)
        events = simulate(model, np.random.default_rng(25))
        assert_array_equal(events, simulate(model, np.random.default_rng(25)))
        self.assertTrue(np.all(np.diff(events) > 0))
        self.assertGreaterEqual(events[0], 0)
        self.assertLess(events[-1], model.duration)

    def test_seeded_recovery_of_background_and_branching(self):
        rng = np.random.default_rng(141)
        truth = Model([0.10, 0.25, 0.08, 0.23], 0.55, 2.0, 3000.0)
        days = [simulate(truth, rng) for _ in range(10)]
        estimate = fit(days, truth.duration, 4, (0.25, 2.0, 16.0))
        self.assertEqual(estimate.beta, truth.beta)
        self.assertAlmostEqual(estimate.eta, truth.eta, delta=0.04)
        assert_allclose(estimate.mu, truth.mu, atol=0.03)


if __name__ == "__main__":
    unittest.main()
