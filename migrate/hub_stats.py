"""Aggregate per-episode statistics into dataset-level statistics.

Why this exists
---------------
A real LeRobot v2.1 dataset on the Hub does **not** ship a single aggregate
``meta/stats.json``. It ships ``meta/episodes_stats.jsonl`` -- one record per
episode::

    {"episode_index": 0, "stats": {"<feature>": {"min": [...], "max": [...],
                                                 "mean": [...], "std": [...],
                                                 "count": [n]}}}

The rest of this package models v2.1 statistics as one ``FeatureStatsV21`` per
feature, so the per-episode records have to be combined. Combining ``min``,
``max`` and ``count`` is obvious. Combining ``mean`` and ``std`` is where
naive implementations go wrong: **the mean of the per-episode standard
deviations is not the standard deviation of the pooled data**, and the mean of
the per-episode means is only correct when every episode has the same length.

The identities used here
------------------------
For groups *i* with sizes :math:`n_i`, means :math:`\\mu_i` and standard
deviations :math:`\\sigma_i`, writing :math:`N = \\sum n_i`:

    pooled mean      mu   = sum(n_i * mu_i) / N
    pooled 2nd mom.  E[X2] = sum(n_i * (sigma_i^2 + mu_i^2)) / N
    pooled variance  var  = E[X2] - mu^2
    pooled std       sigma = sqrt(max(var, 0))

The ``max(var, 0)`` guard is for floating-point error only; a genuinely
negative pooled variance is impossible and would mean the inputs disagree.

Everything is element-wise: these fields are vectors (one entry per channel or
per motor), and every episode must agree on their length.

Standard library only -- no numpy.
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, List, Mapping, Sequence

from migrate.model import FeatureStatsV21


class StatsAggregationError(Exception):
    """Raised when per-episode statistics cannot be combined."""


def _is_seq(value) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes))


def shape_of(value) -> List[int]:
    """Nesting shape of a statistics field. ``[]`` for a bare number.

    Image features carry per-channel statistics shaped like the image layout
    -- ``lerobot/pusht@v2.1`` stores ``observation.image`` stats as ``[3,1,1]``
    (channel, height, width), i.e. a list of lists of lists. Vector features
    such as ``action`` are a flat ``[2]``. Both have to work.
    """
    shape: List[int] = []
    node = value
    while _is_seq(node):
        shape.append(len(node))
        if not node:
            break
        node = node[0]
    # A bare number is treated as a 1-vector so that the aggregate always
    # satisfies FeatureStatsV21's List[float] contract. Only the synthetic
    # fixtures use bare numbers; real datasets always nest at least once.
    return shape or [1]


def flatten(value, field: str, feature: str) -> List[float]:
    """Depth-first flatten to a list of floats, whatever the nesting."""
    out: List[float] = []

    def walk(node):
        if _is_seq(node):
            for child in node:
                walk(child)
            return
        # Booleans are legitimate here: v2.1 datasets carry boolean features
        # (``next.done``, ``next.success`` on lerobot/pusht), whose min/max are
        # true/false. False->0.0 and True->1.0 is what their mean and std are
        # already computed against, so coercing is not a reinterpretation.
        if isinstance(node, bool):
            out.append(1.0 if node else 0.0)
            return
        if not isinstance(node, (int, float)):
            raise StatsAggregationError(
                "feature %r: field %r has a non-numeric entry (%s)"
                % (feature, field, type(node).__name__)
            )
        out.append(float(node))

    walk(value)
    return out


def reshape(flat: List[float], shape: List[int]):
    """Inverse of :func:`flatten` for a regular (non-ragged) shape."""
    if not shape:
        return flat[0] if flat else None
    if len(shape) == 1:
        return list(flat[: shape[0]])
    step = 1
    for n in shape[1:]:
        step *= n
    return [reshape(flat[i * step : (i + 1) * step], shape[1:]) for i in range(shape[0])]


def _as_vector(value, field: str, feature: str) -> List[float]:
    """Statistics fields flattened to a vector; a scalar becomes a 1-vector."""
    if _is_seq(value) or isinstance(value, (int, float)):
        return flatten(value, field, feature)
    raise StatsAggregationError(
        "feature %r: field %r is neither a number nor a list (got %s)"
        % (feature, field, type(value).__name__)
    )


def _count_of(raw: Mapping, feature: str) -> int:
    """``count`` is a 1-vector in real datasets and an int in the synthetic
    fixtures; accept both, reject anything that is not a whole number."""
    value = raw.get("count")
    if value is None:
        raise StatsAggregationError("feature %r: stats record has no 'count'" % feature)
    vec = _as_vector(value, "count", feature)
    if len(vec) != 1:
        raise StatsAggregationError(
            "feature %r: expected a single 'count', got %d values" % (feature, len(vec))
        )
    n = vec[0]
    if n < 0 or n != int(n):
        raise StatsAggregationError("feature %r: 'count' is not a whole number >= 0" % feature)
    return int(n)


def aggregate_feature(records: Iterable[Mapping], feature: str) -> FeatureStatsV21:
    """Combine one feature's per-episode stats records into one.

    ``records`` are the per-episode ``stats[feature]`` mappings, in any order.
    Episodes whose ``count`` is 0 contribute nothing and are skipped, so a
    feature that is declared but never populated aggregates to ``count == 0``
    rather than raising.
    """
    total = 0
    dim = None
    shape: List[int] = []
    mins: List[float] = []
    maxs: List[float] = []
    weighted_mean: List[float] = []
    weighted_second: List[float] = []

    for raw in records:
        n = _count_of(raw, feature)
        if n == 0:
            continue
        if dim is None:
            shape = shape_of(raw["min"])
        mn = _as_vector(raw["min"], "min", feature)
        mx = _as_vector(raw["max"], "max", feature)
        mu = _as_vector(raw["mean"], "mean", feature)
        sd = _as_vector(raw["std"], "std", feature)

        widths = {len(mn), len(mx), len(mu), len(sd)}
        if len(widths) != 1:
            raise StatsAggregationError(
                "feature %r: min/max/mean/std have different lengths %s"
                % (feature, sorted(widths))
            )
        width = widths.pop()

        if dim is None:
            dim = width
            mins, maxs = list(mn), list(mx)
            weighted_mean = [0.0] * dim
            weighted_second = [0.0] * dim
        elif width != dim:
            raise StatsAggregationError(
                "feature %r: episode vectors disagree in length (%d vs %d)"
                % (feature, width, dim)
            )
        else:
            mins = [min(a, b) for a, b in zip(mins, mn)]
            maxs = [max(a, b) for a, b in zip(maxs, mx)]

        for j in range(dim):
            weighted_mean[j] += n * mu[j]
            weighted_second[j] += n * (sd[j] * sd[j] + mu[j] * mu[j])
        total += n

    if dim is None or total == 0:
        return FeatureStatsV21(min=[], max=[], mean=[], std=[], count=0)

    mean = [w / total for w in weighted_mean]
    std: List[float] = []
    for j in range(dim):
        var = weighted_second[j] / total - mean[j] * mean[j]
        std.append(math.sqrt(var) if var > 0.0 else 0.0)

    # Give the aggregate the same nesting the source had, so an image feature
    # stays [3,1,1] rather than silently becoming a flat 3-vector.
    return FeatureStatsV21(
        min=reshape(mins, shape),
        max=reshape(maxs, shape),
        mean=reshape(mean, shape),
        std=reshape(std, shape),
        count=total,
    )


def aggregate_episode_stats(rows: Iterable[Mapping]) -> Dict[str, FeatureStatsV21]:
    """Combine ``meta/episodes_stats.jsonl`` rows into per-feature statistics.

    Each row is ``{"episode_index": int, "stats": {feature: {...}}}``. Features
    are collected across every row, so a feature that appears in only some
    episodes is still aggregated (over the episodes that have it).
    """
    stats, problems = aggregate_episode_stats_lenient(rows)
    if problems:
        first = sorted(problems.items())[0]
        raise StatsAggregationError("feature %r: %s" % first)
    return stats


def aggregate_episode_stats_lenient(rows: Iterable[Mapping]):
    """Same as :func:`aggregate_episode_stats`, but one bad feature does not
    blind the whole audit.

    Returns ``(stats, problems)``. A feature that cannot be aggregated gets an
    empty ``FeatureStatsV21`` and an entry in ``problems`` explaining why, so
    the caller can *report* it instead of dying on it. A validation tool that
    crashes on the first surprise tells you nothing about the other 99% of the
    dataset -- and real datasets are made of surprises.

    Structural problems with the file itself (a row with no ``stats``, a
    repeated ``episode_index``) still raise: those are not one feature being
    odd, they mean the file cannot be trusted at all.
    """
    per_feature: Dict[str, List[Mapping]] = {}
    seen_episodes = set()
    for row in rows:
        if "stats" not in row:
            raise StatsAggregationError(
                "episodes_stats row has no 'stats' key (episode_index=%r)"
                % row.get("episode_index")
            )
        idx = row.get("episode_index")
        if idx in seen_episodes:
            raise StatsAggregationError("episode_index %r appears more than once" % idx)
        seen_episodes.add(idx)
        for feature, raw in row["stats"].items():
            per_feature.setdefault(feature, []).append(raw)

    stats: Dict[str, FeatureStatsV21] = {}
    problems: Dict[str, str] = {}
    for name, recs in per_feature.items():
        try:
            stats[name] = aggregate_feature(recs, name)
        except StatsAggregationError as exc:
            stats[name] = FeatureStatsV21(min=[], max=[], mean=[], std=[], count=0)
            problems[name] = str(exc).split(": ", 1)[-1]
    return stats, problems


def episode_frame_counts(rows: Iterable[Mapping]) -> Dict[int, int]:
    """Frames per episode as the *statistics* report them.

    This is deliberately separate from the episode lengths declared in
    ``meta/episodes.jsonl``. The two are independent statements about the same
    dataset, which is what makes comparing them worth doing.
    """
    counts: Dict[int, int] = {}
    for row in rows:
        idx = row.get("episode_index")
        stats = row.get("stats") or {}
        per_feature = {name: _count_of(raw, name) for name, raw in stats.items()}
        populated = [n for n in per_feature.values() if n > 0]
        counts[idx] = max(populated) if populated else 0
    return counts
