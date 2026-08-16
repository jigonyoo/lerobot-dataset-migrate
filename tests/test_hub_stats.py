"""Tests for aggregating per-episode statistics.

The point of the arithmetic tests is that they are *known-answer* tests: the
expected values are computed from the raw numbers by an independent route
(plain Python over the concatenated data), not by re-running the function
under test. If the pooling identities are wrong, these fail.
"""
from __future__ import annotations

import math
import statistics
import unittest

from migrate.hub_stats import (
    StatsAggregationError,
    aggregate_episode_stats,
    aggregate_feature,
    episode_frame_counts,
)


def stats_of(values):
    """Per-episode stats record for a 1-dimensional feature."""
    n = len(values)
    mu = sum(values) / n
    var = sum((v - mu) ** 2 for v in values) / n          # population variance
    return {"min": [min(values)], "max": [max(values)], "mean": [mu],
            "std": [math.sqrt(var)], "count": [n]}


class TestKnownAnswer(unittest.TestCase):
    def test_pooled_stats_match_the_concatenated_data(self):
        # Deliberately unequal episode lengths: this is exactly the case where
        # averaging the per-episode means and stds gives the wrong answer.
        a = [1.0, 2.0, 3.0]
        b = [10.0, 20.0]
        c = [7.0]
        merged = a + b + c

        got = aggregate_feature([stats_of(a), stats_of(b), stats_of(c)], "f")

        self.assertEqual(got.count, len(merged))
        self.assertEqual(got.min, [min(merged)])
        self.assertEqual(got.max, [max(merged)])
        self.assertAlmostEqual(got.mean[0], sum(merged) / len(merged), places=12)
        self.assertAlmostEqual(got.std[0], statistics.pstdev(merged), places=12)

    def test_naive_averaging_would_have_been_wrong(self):
        """Guards the guard: confirm the naive answer really does differ, so
        that a passing known-answer test is not a coincidence."""
        a, b = [1.0, 2.0, 3.0], [10.0, 20.0]
        merged = a + b
        naive_mean = (statistics.fmean(a) + statistics.fmean(b)) / 2
        naive_std = (statistics.pstdev(a) + statistics.pstdev(b)) / 2
        self.assertNotAlmostEqual(naive_mean, sum(merged) / len(merged), places=6)
        self.assertNotAlmostEqual(naive_std, statistics.pstdev(merged), places=6)

    def test_multidimensional_is_elementwise(self):
        rows = [
            {"min": [0.0, 5.0], "max": [1.0, 9.0], "mean": [0.5, 7.0], "std": [0.5, 2.0], "count": [2]},
            {"min": [-1.0, 6.0], "max": [3.0, 8.0], "mean": [1.0, 7.0], "std": [2.0, 1.0], "count": [2]},
        ]
        got = aggregate_feature(rows, "f")
        self.assertEqual(got.min, [-1.0, 5.0])
        self.assertEqual(got.max, [3.0, 9.0])
        self.assertEqual(got.count, 4)
        self.assertAlmostEqual(got.mean[0], 0.75, places=12)
        self.assertAlmostEqual(got.mean[1], 7.0, places=12)

    def test_single_episode_is_returned_unchanged(self):
        one = stats_of([4.0, 4.0, 10.0])
        got = aggregate_feature([one], "f")
        self.assertAlmostEqual(got.mean[0], one["mean"][0], places=12)
        self.assertAlmostEqual(got.std[0], one["std"][0], places=12)

    def test_identical_episodes_keep_the_same_std(self):
        one = stats_of([1.0, 2.0, 3.0])
        got = aggregate_feature([one, one, one], "f")
        self.assertAlmostEqual(got.std[0], one["std"][0], places=12)
        self.assertEqual(got.count, 9)

    def test_zero_variance_stays_zero_and_never_goes_negative(self):
        flat = stats_of([2.0, 2.0, 2.0])
        got = aggregate_feature([flat, flat], "f")
        self.assertEqual(got.std, [0.0])


class TestShapes(unittest.TestCase):
    def test_scalar_fields_are_accepted(self):
        got = aggregate_feature([{"min": 0, "max": 1, "mean": 0.5, "std": 0.5, "count": 4}], "f")
        self.assertEqual(got.count, 4)
        self.assertEqual(got.min, [0.0])

    def test_empty_feature_aggregates_to_count_zero(self):
        got = aggregate_feature([{"min": [], "max": [], "mean": [], "std": [], "count": [0]}], "f")
        self.assertEqual(got.count, 0)
        self.assertEqual(got.mean, [])

    def test_mismatched_vector_lengths_raise(self):
        rows = [
            {"min": [0.0], "max": [1.0], "mean": [0.5], "std": [0.1], "count": [1]},
            {"min": [0.0, 0.0], "max": [1.0, 1.0], "mean": [0.5, 0.5], "std": [0.1, 0.1], "count": [1]},
        ]
        with self.assertRaises(StatsAggregationError):
            aggregate_feature(rows, "f")

    def test_missing_count_raises(self):
        with self.assertRaises(StatsAggregationError):
            aggregate_feature([{"min": [0], "max": [1], "mean": [0.5], "std": [0.1]}], "f")

    def test_duplicate_episode_index_raises(self):
        row = {"episode_index": 0, "stats": {"f": stats_of([1.0])}}
        with self.assertRaises(StatsAggregationError):
            aggregate_episode_stats([row, dict(row)])


class TestFrameCounts(unittest.TestCase):
    def test_counts_come_from_the_populated_features(self):
        rows = [
            {"episode_index": 0, "stats": {"a": stats_of([1.0, 2.0]),
                                           "b": {"min": [], "max": [], "mean": [], "std": [], "count": [0]}}},
            {"episode_index": 1, "stats": {"a": stats_of([1.0, 2.0, 3.0])}},
        ]
        self.assertEqual(episode_frame_counts(rows), {0: 2, 1: 3})


class TestRealWorldNesting(unittest.TestCase):
    """Shapes measured on lerobot/pusht@v2.1 (2026-08-16).

    Image features carry per-channel statistics nested as [3,1,1]; vector
    features are flat. The synthetic fixtures only ever had flat vectors, so
    this class exists because the real dataset broke the first implementation.
    """

    @staticmethod
    def img(mins, maxs, means, stds, n):
        wrap = lambda v: [[[x]] for x in v]      # noqa: E731  -> shape [3,1,1]
        return {"min": wrap(mins), "max": wrap(maxs), "mean": wrap(means),
                "std": wrap(stds), "count": [n]}

    def test_nested_image_stats_aggregate_and_keep_their_shape(self):
        a = self.img([0.0, 0.1, 0.2], [1.0, 0.9, 0.8], [0.5, 0.4, 0.3], [0.2, 0.2, 0.2], 10)
        b = self.img([0.05, 0.0, 0.3], [0.95, 1.0, 0.7], [0.5, 0.6, 0.4], [0.2, 0.2, 0.2], 30)
        got = aggregate_feature([a, b], "observation.image")

        self.assertEqual(got.count, 40)
        self.assertEqual(got.min, [[[0.0]], [[0.0]], [[0.2]]])
        self.assertEqual(got.max, [[[1.0]], [[1.0]], [[0.8]]])
        # count-weighted, not a plain average: (10*0.4 + 30*0.6)/40 = 0.55
        self.assertAlmostEqual(got.mean[1][0][0], 0.55, places=12)

    def test_shape_helpers_round_trip(self):
        from migrate.hub_stats import flatten, reshape, shape_of
        nested = [[[1.0]], [[2.0]], [[3.0]]]
        s = shape_of(nested)
        self.assertEqual(s, [3, 1, 1])
        self.assertEqual(reshape(flatten(nested, "min", "f"), s), nested)

    def test_scalar_count_alongside_nested_fields(self):
        rec = {"min": [[[0.0]]], "max": [[[1.0]]], "mean": [[[0.5]]],
               "std": [[[0.1]]], "count": 4}
        got = aggregate_feature([rec], "f")
        self.assertEqual(got.count, 4)
        self.assertEqual(got.min, [[[0.0]]])


class TestRealWorldTypes(unittest.TestCase):
    """More shapes measured on lerobot/pusht@v2.1 (2026-08-16)."""

    def test_boolean_features_are_accepted(self):
        # next.done / next.success are booleans; min/max come back as
        # false/true, and their mean is the rate of True.
        rows = [
            {"min": [False], "max": [True], "mean": [0.2], "std": [0.4], "count": [10]},
            {"min": [False], "max": [False], "mean": [0.0], "std": [0.0], "count": [10]},
        ]
        got = aggregate_feature(rows, "next.done")
        self.assertEqual(got.min, [0.0])
        self.assertEqual(got.max, [1.0])
        self.assertAlmostEqual(got.mean[0], 0.1, places=12)
        self.assertEqual(got.count, 20)

    def test_a_single_bad_feature_does_not_blind_the_rest(self):
        from migrate.hub_stats import aggregate_episode_stats_lenient
        rows = [{
            "episode_index": 0,
            "stats": {
                "good": stats_of([1.0, 2.0]),
                "bad": {"min": ["x"], "max": [1], "mean": [0.5], "std": [0.1], "count": [2]},
            },
        }]
        stats, problems = aggregate_episode_stats_lenient(rows)
        self.assertEqual(stats["good"].count, 2)      # 나머지는 살아 있다
        self.assertEqual(stats["bad"].count, 0)
        self.assertIn("bad", problems)
        self.assertNotIn("good", problems)

    def test_structural_damage_still_raises(self):
        from migrate.hub_stats import aggregate_episode_stats_lenient
        with self.assertRaises(StatsAggregationError):
            aggregate_episode_stats_lenient([{"episode_index": 0}])   # stats 키 없음


if __name__ == "__main__":
    unittest.main()
