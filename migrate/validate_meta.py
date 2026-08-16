"""Checks that can be answered from a v2.1 dataset's **metadata alone**.

What this is, and what it is not
--------------------------------
Frame rows in a real v2.1 dataset are Parquet, and this package does not read
Parquet. So the four checks in ``validate`` that count actual frame rows
cannot run. Rather than approximate them and call the result a pass, this
module does two separate things:

1. runs the metadata-level checks below, each of which compares **two
   independent statements the dataset makes about itself** -- a disagreement
   is a real defect, found without opening a single frame; and
2. reports every frame-level check as ``unverified`` with the reason, so a
   metadata-level run can never be mistaken for a full one.

A metadata-level pass means "the dataset's own bookkeeping is self-consistent."
It does **not** mean "the frame data is intact." Those are different claims and
this module is careful not to blur them.

Standard library only.
"""
from __future__ import annotations

from typing import Dict, List, Mapping

from migrate.hub_stats import episode_frame_counts
from migrate.model import DatasetBundleV21
from migrate.validate import CheckResult

FRAME_LEVEL_CHECKS = (
    "frame_count_preserved",
    "feature_populated",
    "metadata_integrity",
    "index_continuity",
)

UNREAD_REASON = (
    "frame rows were not read (real v2.1 stores them as Parquet; this run is "
    "metadata-level), so this check has no data to run against"
)


def check_declared_episode_count(v21: DatasetBundleV21) -> CheckResult:
    """``info.total_episodes`` against the number of rows in episodes.jsonl."""
    declared = v21.info.total_episodes
    actual = len(v21.episodes)
    ok = declared == actual
    return CheckResult(
        name="declared_episode_count",
        status="pass" if ok else "fail",
        detail=(
            "info.total_episodes matches the episode records"
            if ok
            else "info.total_episodes disagrees with meta/episodes.jsonl"
        ),
        evidence={"info_total_episodes": declared, "episode_records": actual},
    )


def check_declared_frame_total(v21: DatasetBundleV21) -> CheckResult:
    """``info.total_frames`` against the sum of the declared episode lengths."""
    declared = v21.info.total_frames
    summed = sum(e.length for e in v21.episodes)
    ok = declared == summed
    return CheckResult(
        name="declared_frame_total",
        status="pass" if ok else "fail",
        detail=(
            "info.total_frames equals the sum of episode lengths"
            if ok
            else "info.total_frames disagrees with the sum of episode lengths"
        ),
        evidence={"info_total_frames": declared, "sum_of_episode_lengths": summed,
                  "difference": declared - summed},
    )


def check_declared_task_count(v21: DatasetBundleV21) -> CheckResult:
    declared = v21.info.total_tasks
    actual = len(v21.tasks)
    ok = declared == actual
    return CheckResult(
        name="declared_task_count",
        status="pass" if ok else "fail",
        detail=("info.total_tasks matches meta/tasks.jsonl" if ok
                else "info.total_tasks disagrees with meta/tasks.jsonl"),
        evidence={"info_total_tasks": declared, "task_records": actual},
    )


def check_episode_index_continuity(v21: DatasetBundleV21) -> CheckResult:
    """Episode indices should be 0..N-1 with no gaps and no repeats."""
    idx = sorted(e.episode_index for e in v21.episodes)
    expected = list(range(len(idx)))
    duplicates = sorted({i for i in idx if idx.count(i) > 1})
    ok = idx == expected
    return CheckResult(
        name="episode_index_continuity",
        status="pass" if ok else "fail",
        detail=("episode indices are contiguous from 0" if ok
                else "episode indices are not a contiguous 0..N-1 range"),
        evidence={"count": len(idx), "duplicates": duplicates[:10],
                  "first": idx[:3], "last": idx[-3:]},
    )


def check_stats_counts_match_episode_lengths(
    v21: DatasetBundleV21, episode_stats_rows: List[Mapping]
) -> CheckResult:
    """Per-episode statistics counts against the declared episode lengths.

    This is the check worth having. ``meta/episodes.jsonl`` and
    ``meta/episodes_stats.jsonl`` are written by different parts of the
    pipeline and describe the same episodes, so a disagreement means one of
    them is wrong -- which is the shape of the episode/frame corruption
    reported upstream as LeRobot issue #2401.
    """
    if not episode_stats_rows:
        return CheckResult(
            name="stats_counts_match_episode_lengths",
            status="unverified",
            detail="no meta/episodes_stats.jsonl in this dataset, so there is "
                   "no second statement to compare episode lengths against",
            evidence={},
        )
    by_stats: Dict[int, int] = episode_frame_counts(episode_stats_rows)
    by_meta: Dict[int, int] = {e.episode_index: e.length for e in v21.episodes}

    only_in_meta = sorted(set(by_meta) - set(by_stats))
    only_in_stats = sorted(set(by_stats) - set(by_meta))
    mismatches = [
        {"episode_index": i, "episodes_jsonl_length": by_meta[i],
         "episodes_stats_count": by_stats[i]}
        for i in sorted(set(by_meta) & set(by_stats))
        if by_meta[i] != by_stats[i]
    ]
    ok = not mismatches and not only_in_meta and not only_in_stats
    return CheckResult(
        name="stats_counts_match_episode_lengths",
        status="pass" if ok else "fail",
        detail=(
            "every episode's statistics count equals its declared length"
            if ok
            else "episode lengths and statistics counts disagree"
        ),
        evidence={
            "episodes_compared": len(set(by_meta) & set(by_stats)),
            "mismatched_episodes": len(mismatches),
            "examples": mismatches[:5],
            "only_in_episodes_jsonl": only_in_meta[:5],
            "only_in_episodes_stats": only_in_stats[:5],
        },
    )


def check_every_feature_has_stats(v21: DatasetBundleV21) -> CheckResult:
    """Features declared in info.json that carry no statistics at all."""
    declared = set(v21.info.features)
    with_stats = {name for name, s in v21.stats.items() if s.count > 0}
    missing = sorted(declared - with_stats)
    extra = sorted(set(v21.stats) - declared)
    ok = not missing and not extra
    return CheckResult(
        name="every_feature_has_stats",
        status="pass" if ok else "fail",
        detail=("every declared feature has populated statistics, and no "
                "statistics exist for undeclared features" if ok
                else "declared features and statistics do not line up"),
        evidence={"declared": len(declared), "with_stats": len(with_stats),
                  "declared_without_stats": missing[:10],
                  "stats_for_undeclared": extra[:10]},
    )


def check_all_features_aggregated(v21: DatasetBundleV21) -> CheckResult:
    """Features whose per-episode statistics could not be combined.

    This is reported rather than raised. A statistics record this tool cannot
    read is a fact about the dataset worth telling you -- it is not a reason to
    say nothing about the rest of it.
    """
    problems: Dict[str, str] = getattr(v21, "stats_problems", {}) or {}
    ok = not problems
    return CheckResult(
        name="all_features_aggregated",
        status="pass" if ok else "fail",
        detail=("every feature's per-episode statistics combined cleanly" if ok
                else "some features' statistics could not be combined"),
        evidence={"failed_features": sorted(problems)[:10],
                  "reasons": {k: problems[k] for k in sorted(problems)[:3]}},
    )


def run_metadata_checks(
    v21: DatasetBundleV21, episode_stats_rows: List[Mapping] | None = None
) -> List[CheckResult]:
    """All metadata-level checks, followed by the frame-level checks declared
    unverified with their reason."""
    rows = episode_stats_rows if episode_stats_rows is not None else (
        getattr(v21, "episode_stats_rows", []) or []
    )
    results = [
        check_declared_episode_count(v21),
        check_declared_frame_total(v21),
        check_declared_task_count(v21),
        check_episode_index_continuity(v21),
        check_stats_counts_match_episode_lengths(v21, rows),
        check_every_feature_has_stats(v21),
        check_all_features_aggregated(v21),
    ]
    results.extend(
        CheckResult(name=name, status="unverified", detail=UNREAD_REASON, evidence={})
        for name in FRAME_LEVEL_CHECKS
    )
    return results


def summarise(results: List[CheckResult]) -> Dict[str, int]:
    out = {"pass": 0, "fail": 0, "unverified": 0}
    for r in results:
        out[r.status] = out.get(r.status, 0) + 1
    return out
