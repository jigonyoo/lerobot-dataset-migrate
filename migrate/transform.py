"""v2.1 -> v3 field/layout mapping.

Each mapping rule is its own small function with a docstring explaining
exactly what changes and why, per the documented (synthetic) schema
described in SCHEMA.md. `migrate_bundle()` composes them in order.

Rules implemented:
  1. rename_dataset_info   - chunks_size -> chunk_size; codebase_version bump
  2. restructure_features  - add explicit feature_index; synthesize `names`
                              when v2.1 left it null
  3. rename_tasks           - task_index -> index
  4. restructure_episodes   - episode_index -> index; length -> num_frames;
                              add frame_start_index / frame_end_index computed
                              as a running cumulative offset over ordered
                              episodes (this is the "restructured episode
                              index" v3 introduces for direct-offset lookup)
  5. copy_frames             - frame rows are carried over unchanged; v3 does
                              not change per-frame layout, only how episode
                              boundaries are recorded in metadata
  6. move_and_rename_stats   - stats.json's `count` field is renamed to
                              `num_samples` and the whole table is treated as
                              the dataset-level aggregate (mirrors v3 moving
                              from a single flat stats table to a
                              per-feature aggregate keyed the same way)

This module performs a *structural* mapping only. It does not repair or
second-guess the input: if the v2.1 source data is internally inconsistent
(e.g. a declared episode length that doesn't match the number of frame rows
actually present), that inconsistency is carried through into the v3 output
unchanged. Catching that kind of problem is validate.py's job, not this
module's -- migration should not silently "fix" data behind the operator's
back.
"""
from __future__ import annotations

from typing import Dict, List

from migrate.model import (
    DatasetBundleV21,
    DatasetBundleV3,
    DatasetInfoV3,
    EpisodeV3,
    FeatureSpecV3,
    FeatureStatsV3,
    FrameV3,
    TaskV3,
)

CODEBASE_VERSION_V3 = "v3.0"


def rename_dataset_info(bundle: DatasetBundleV21, features: Dict[str, FeatureSpecV3]) -> DatasetInfoV3:
    """Rule 1: `chunks_size` -> `chunk_size`; codebase_version bumped to v3.

    All other DatasetInfo fields (robot_type, fps, total_* counters) carry
    over as-is. total_frames/total_episodes/total_tasks are copied verbatim
    from the v2.1 source at this stage -- validate.py separately checks
    that those declared counters match what's actually present.
    """
    info = bundle.info
    return DatasetInfoV3(
        codebase_version=CODEBASE_VERSION_V3,
        robot_type=info.robot_type,
        fps=info.fps,
        features=features,
        total_episodes=info.total_episodes,
        total_frames=info.total_frames,
        total_tasks=info.total_tasks,
        chunk_size=info.chunks_size,
    )


def restructure_features(bundle: DatasetBundleV21) -> Dict[str, FeatureSpecV3]:
    """Rule 2: every feature gets an explicit `feature_index` (features are
    enumerated in sorted-name order, so the mapping is deterministic), and
    `names` becomes required -- when v2.1 left `names` null, v3 synthesizes
    positional names ("dim_0", "dim_1", ...) from the declared shape.

    No feature is dropped or added here: the output key set is always
    exactly equal to the input key set.
    """
    out: Dict[str, FeatureSpecV3] = {}
    for idx, name in enumerate(sorted(bundle.info.features.keys())):
        spec = bundle.info.features[name]
        names = spec.names if spec.names is not None else ["dim_%d" % i for i in range(spec.shape[0])]
        out[name] = FeatureSpecV3(dtype=spec.dtype, shape=list(spec.shape), names=names, feature_index=idx)
    return out


def rename_tasks(bundle: DatasetBundleV21) -> List[TaskV3]:
    """Rule 3: `task_index` -> `index`. Task text is unchanged."""
    return [TaskV3(index=t.task_index, task=t.task) for t in bundle.tasks]


def restructure_episodes(bundle: DatasetBundleV21) -> List[EpisodeV3]:
    """Rule 4: `episode_index` -> `index`, `length` -> `num_frames`, and two
    new fields are added: `frame_start_index` / `frame_end_index`, a
    cumulative offset pair computed by walking episodes in index order and
    summing declared `num_frames`. This lets v3 consumers slice a
    concatenated frame table by offset instead of re-scanning per-episode
    files, which is the documented motivation for the restructure.

    Offsets are derived purely from the *declared* length carried over from
    v2.1 -- they are not cross-checked against actual frame row counts here.
    That cross-check is validate.py's `check_frame_count_preserved` and
    `check_metadata_integrity`.
    """
    episodes = sorted(bundle.episodes, key=lambda e: e.episode_index)
    out: List[EpisodeV3] = []
    running = 0
    for ep in episodes:
        start = running
        end = running + ep.length
        out.append(
            EpisodeV3(
                index=ep.episode_index,
                num_frames=ep.length,
                tasks=list(ep.tasks),
                frame_start_index=start,
                frame_end_index=end,
            )
        )
        running = end
    return out


def copy_frames(bundle: DatasetBundleV21) -> List[FrameV3]:
    """Rule 5: frame rows carry over unchanged. v3 does not alter per-frame
    fields or values -- only the episode-level metadata that describes how
    frames are grouped and offset changes. This function performs a value
    copy (not a reference share) so downstream mutation of the v3 bundle
    can never leak back into the source v2.1 bundle.
    """
    return [
        FrameV3(
            episode_index=f.episode_index,
            frame_index=f.frame_index,
            timestamp=f.timestamp,
            data={k: list(v) for k, v in f.data.items()},
        )
        for f in bundle.frames
    ]


def move_and_rename_stats(bundle: DatasetBundleV21) -> Dict[str, FeatureStatsV3]:
    """Rule 6: `stats.json`'s per-feature `count` field is renamed to
    `num_samples`; min/max/mean/std values are copied unchanged. A feature
    with no stats entry in v2.1 (because it was never populated in any
    frame) simply has no entry in v3 either -- it is not fabricated here.
    Detecting that absence as a problem is validate.py's job.
    """
    return {
        name: FeatureStatsV3(min=list(s.min), max=list(s.max), mean=list(s.mean), std=list(s.std), num_samples=s.count)
        for name, s in bundle.stats.items()
    }


def migrate_bundle(bundle: DatasetBundleV21) -> DatasetBundleV3:
    """Apply all six mapping rules and return the resulting v3 bundle.

    This function never drops an episode, a feature, or a frame: the count
    of each in the output always equals the count in the input. It also
    never fabricates data the input didn't have (e.g. it will not invent
    stats for an unpopulated feature). Both properties are covered by
    tests in tests/test_migrate.py.
    """
    features_v3 = restructure_features(bundle)
    info_v3 = rename_dataset_info(bundle, features_v3)
    tasks_v3 = rename_tasks(bundle)
    episodes_v3 = restructure_episodes(bundle)
    frames_v3 = copy_frames(bundle)
    stats_v3 = move_and_rename_stats(bundle)
    return DatasetBundleV3(info=info_v3, tasks=tasks_v3, episodes=episodes_v3, frames=frames_v3, stats=stats_v3)
