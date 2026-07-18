"""Post-migration validation: measured checks, not guesses.

Every CheckResult below is produced by actually counting/comparing values
present in the v2.1 source bundle and/or the migrated v3 bundle -- nothing
here is inferred from sensor/action semantics (this tool does not know or
care what "observation.state" means physically; it only checks structural
and numeric integrity of the migration).

status is one of:
  "pass"       -- measured and confirmed preserved/consistent
  "fail"       -- measured and found to be a real discrepancy, with evidence
  "unverified" -- could not be checked from the data available (e.g. a
                  feature declared but never populated has no stats to
                  compare)

report.py groups results by status into the four-section report:
Confirmed preserved / Likely issues / Unverified / Additional data needed
(the last section is static commentary, not a computed check -- see
report.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

from migrate.model import DatasetBundleV21, DatasetBundleV3


@dataclass
class CheckResult:
    name: str
    status: str  # "pass" | "fail" | "unverified"
    detail: str
    evidence: Dict[str, Any] = field(default_factory=dict)


def _frames_by_episode(frames, key="episode_index") -> Dict[int, list]:
    out: Dict[int, list] = {}
    for f in frames:
        out.setdefault(getattr(f, key), []).append(f)
    return out


def check_frame_count_preserved(v21: DatasetBundleV21, v3: DatasetBundleV3) -> CheckResult:
    """Per episode: does the actual number of frame rows in the v3 output
    equal that episode's declared num_frames? (This also transitively
    catches a v2.1 source where the declared length never matched the
    actual frame rows, since migration carries the declared length through
    unchanged.)
    """
    v3_frames_by_ep = _frames_by_episode(v3.frames)
    mismatches = []
    for ep in sorted(v3.episodes, key=lambda e: e.index):
        actual = len(v3_frames_by_ep.get(ep.index, []))
        if actual != ep.num_frames:
            mismatches.append({"episode_index": ep.index, "declared_num_frames": ep.num_frames, "actual_frame_rows": actual})
    if mismatches:
        return CheckResult(
            name="frame_count_preserved",
            status="fail",
            detail="%d episode(s) have a declared/actual frame-count mismatch" % len(mismatches),
            evidence={"mismatches": mismatches},
        )
    return CheckResult(
        name="frame_count_preserved",
        status="pass",
        detail="all %d episodes: declared num_frames matches actual frame rows" % len(v3.episodes),
        evidence={"episodes_checked": len(v3.episodes)},
    )


def check_no_dropped_features(v21: DatasetBundleV21, v3: DatasetBundleV3) -> CheckResult:
    """Declared feature key set must be identical before and after migration."""
    before = set(v21.info.features.keys())
    after = set(v3.info.features.keys())
    dropped = sorted(before - after)
    added = sorted(after - before)
    if dropped or added:
        return CheckResult(
            name="no_dropped_features",
            status="fail",
            detail="feature key set changed during migration",
            evidence={"dropped": dropped, "added": added},
        )
    return CheckResult(
        name="no_dropped_features",
        status="pass",
        detail="all %d declared features present after migration" % len(before),
        evidence={"features": sorted(before)},
    )


def check_feature_populated(v21: DatasetBundleV21, v3: DatasetBundleV3) -> CheckResult:
    """Every feature declared in meta/info.json should appear in at least
    one frame's data dict. A declared-but-never-populated feature usually
    means the writer forgot to fill it in, or metadata drifted from data --
    either way it's worth flagging even though it isn't a migration bug
    per se (the same absence exists in the v2.1 source).
    """
    populated = set()
    for f in v3.frames:
        populated.update(f.data.keys())
    declared = set(v3.info.features.keys())
    unpopulated = sorted(declared - populated)
    if unpopulated:
        return CheckResult(
            name="feature_populated_in_frames",
            status="fail",
            detail="%d declared feature(s) never appear in any frame's data" % len(unpopulated),
            evidence={"unpopulated_features": unpopulated},
        )
    return CheckResult(
        name="feature_populated_in_frames",
        status="pass",
        detail="all declared features appear in at least one frame",
        evidence={"features": sorted(declared)},
    )


def check_metadata_integrity(v21: DatasetBundleV21, v3: DatasetBundleV3) -> CheckResult:
    """DatasetInfoV3 counters (total_episodes / total_frames / total_tasks)
    must match what's actually present in the migrated bundle.
    """
    problems = {}
    actual_episodes = len(v3.episodes)
    if v3.info.total_episodes != actual_episodes:
        problems["total_episodes"] = {"declared": v3.info.total_episodes, "actual": actual_episodes}
    actual_frames = len(v3.frames)
    if v3.info.total_frames != actual_frames:
        problems["total_frames"] = {"declared": v3.info.total_frames, "actual": actual_frames}
    actual_tasks = len(v3.tasks)
    if v3.info.total_tasks != actual_tasks:
        problems["total_tasks"] = {"declared": v3.info.total_tasks, "actual": actual_tasks}
    if problems:
        return CheckResult(
            name="metadata_integrity",
            status="fail",
            detail="dataset-level counters in info.json do not match actual content",
            evidence=problems,
        )
    return CheckResult(
        name="metadata_integrity",
        status="pass",
        detail="total_episodes/total_frames/total_tasks all match actual content",
        evidence={"total_episodes": actual_episodes, "total_frames": actual_frames, "total_tasks": actual_tasks},
    )


def check_index_continuity(v21: DatasetBundleV21, v3: DatasetBundleV3) -> CheckResult:
    """v3's frame_start_index/frame_end_index offsets must be contiguous
    and gapless: episode 0 starts at 0, and each episode's end equals the
    next episode's start. This checks the *internal consistency* of the
    restructured index itself -- it will pass even if the underlying
    declared num_frames values are wrong relative to real frame data (that
    is what check_frame_count_preserved is for).
    """
    episodes = sorted(v3.episodes, key=lambda e: e.index)
    problems = []
    running = 0
    for ep in episodes:
        if ep.frame_start_index != running:
            problems.append({"episode_index": ep.index, "expected_start": running, "actual_start": ep.frame_start_index})
        expected_end = ep.frame_start_index + ep.num_frames
        if ep.frame_end_index != expected_end:
            problems.append({"episode_index": ep.index, "expected_end": expected_end, "actual_end": ep.frame_end_index})
        running = ep.frame_end_index
    if problems:
        return CheckResult(
            name="index_continuity",
            status="fail",
            detail="episode frame_start_index/frame_end_index offsets are not contiguous",
            evidence={"problems": problems},
        )
    return CheckResult(
        name="index_continuity",
        status="pass",
        detail="episode index offsets are contiguous from 0 to %d across %d episodes" % (running, len(episodes)),
        evidence={"final_offset": running, "episode_count": len(episodes)},
    )


def check_episode_not_dropped(v21: DatasetBundleV21, v3: DatasetBundleV3) -> CheckResult:
    before = {e.episode_index for e in v21.episodes}
    after = {e.index for e in v3.episodes}
    missing = sorted(before - after)
    if missing:
        return CheckResult(
            name="episode_not_dropped",
            status="fail",
            detail="%d episode(s) present in v2.1 are missing from v3" % len(missing),
            evidence={"missing_episode_indices": missing},
        )
    return CheckResult(
        name="episode_not_dropped",
        status="pass",
        detail="all %d episodes carried through migration" % len(before),
        evidence={"episode_count": len(before)},
    )


def check_task_not_dropped(v21: DatasetBundleV21, v3: DatasetBundleV3) -> CheckResult:
    before = {(t.task_index, t.task) for t in v21.tasks}
    after = {(t.index, t.task) for t in v3.tasks}
    missing = sorted(before - after)
    if missing:
        return CheckResult(
            name="task_not_dropped",
            status="fail",
            detail="%d task(s) present in v2.1 are missing from v3" % len(missing),
            evidence={"missing_tasks": missing},
        )
    return CheckResult(
        name="task_not_dropped",
        status="pass",
        detail="all %d tasks carried through migration" % len(before),
        evidence={"task_count": len(before)},
    )


def check_stats_consistency(v21: DatasetBundleV21, v3: DatasetBundleV3) -> CheckResult:
    """For every feature that has a v2.1 stats entry, the migrated v3 stats
    entry must exist with the same num_samples/min/max/mean/std values
    (only the `count` -> `num_samples` rename should have happened).
    Features with no v2.1 stats entry (never populated) are reported as
    unverified rather than failed, since there is nothing to compare.
    """
    problems = []
    unverifiable = []
    declared_features = sorted(v3.info.features.keys())
    for name in declared_features:
        v21_stats = v21.stats.get(name)
        v3_stats = v3.stats.get(name)
        if v21_stats is None:
            unverifiable.append(name)
            continue
        if v3_stats is None:
            problems.append({"feature": name, "issue": "missing from v3 stats"})
            continue
        if (
            v3_stats.num_samples != v21_stats.count
            or v3_stats.min != v21_stats.min
            or v3_stats.max != v21_stats.max
            or v3_stats.mean != v21_stats.mean
            or v3_stats.std != v21_stats.std
        ):
            problems.append({"feature": name, "issue": "value mismatch after rename"})
    if problems:
        return CheckResult(
            name="stats_consistency",
            status="fail",
            detail="%d feature(s) have inconsistent stats after migration" % len(problems),
            evidence={"problems": problems, "unverifiable_features": unverifiable},
        )
    if unverifiable:
        return CheckResult(
            name="stats_consistency",
            status="unverified",
            detail="%d declared feature(s) have no v2.1 stats to compare against (never populated)" % len(unverifiable),
            evidence={"unverifiable_features": unverifiable},
        )
    return CheckResult(
        name="stats_consistency",
        status="pass",
        detail="stats for all %d features consistent (count renamed to num_samples, values unchanged)" % len(declared_features),
        evidence={"features": declared_features},
    )


ALL_CHECKS = [
    check_frame_count_preserved,
    check_no_dropped_features,
    check_feature_populated,
    check_metadata_integrity,
    check_index_continuity,
    check_episode_not_dropped,
    check_task_not_dropped,
    check_stats_consistency,
]


def run_all_checks(v21: DatasetBundleV21, v3: DatasetBundleV3) -> List[CheckResult]:
    return [check(v21, v3) for check in ALL_CHECKS]
