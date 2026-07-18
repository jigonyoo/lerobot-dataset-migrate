"""Deterministically generate a small synthetic LeRobot v2.1 dataset.

This does NOT come from, and is not a copy of, any real robot dataset. It is
a hand-built stand-in that follows the *documented* v2.1 layout closely
enough to exercise the migration and validation logic end to end. See
SCHEMA.md for the layout this generator targets, and README.md's
Limitations section for why this is not a substitute for testing against a
real dataset.

Two variants are produced:

* generate_clean()  -- an internally consistent dataset: declared episode
  lengths match the number of frame rows actually written, and every
  feature declared in meta/info.json appears in every frame's data.

* generate_broken() -- the same dataset with two planted issues so the
  validation step has something real to catch:
    1. episode 1's declared `length` (6) does not match the number of
       frame rows actually present for that episode (5) -- a frame-count
       mismatch.
    2. an extra feature ("observation.velocity") is declared in
       meta/info.json's features table but never appears in any frame's
       data -- a declared-but-unpopulated ("missing") feature.

Frame values are generated from a pure closed-form function of
(episode_index, frame_index, feature slot) -- no `random` module, no
system entropy, no wall-clock timestamps -- so output is guaranteed
byte-identical across runs and across machines.
"""
from __future__ import annotations

import math
import os
from typing import Dict, List

from migrate.model import (
    DatasetBundleV21,
    DatasetInfoV21,
    EpisodeV21,
    FeatureSpecV21,
    FeatureStatsV21,
    FrameV21,
    TaskV21,
)
from migrate.util import ensure_dir, write_json, write_jsonl

FPS = 10
CODEBASE_VERSION_V21 = "v2.1"
CHUNKS_SIZE = 1000

# episode_index -> declared length (what meta/episodes.jsonl says)
CLEAN_DECLARED_LENGTHS = {0: 5, 1: 6, 2: 4}
# episode_index -> actual number of frame rows written to disk
CLEAN_ACTUAL_LENGTHS = {0: 5, 1: 6, 2: 4}

BROKEN_DECLARED_LENGTHS = {0: 5, 1: 6, 2: 4}
BROKEN_ACTUAL_LENGTHS = {0: 5, 1: 5, 2: 4}  # episode 1 short by one frame

EPISODE_TASKS = {
    0: ["pick_and_place"],
    1: ["insert_peg"],
    2: ["pick_and_place"],
}

TASKS = [
    TaskV21(task_index=0, task="pick_and_place"),
    TaskV21(task_index=1, task="insert_peg"),
]

BASE_FEATURES: Dict[str, FeatureSpecV21] = {
    "observation.state": FeatureSpecV21(dtype="float32", shape=[4], names=None),
    "observation.image": FeatureSpecV21(dtype="float32", shape=[3], names=None),
    "action": FeatureSpecV21(dtype="float32", shape=[2], names=None),
}

# The extra feature planted in the broken variant: declared, never populated.
EXTRA_FEATURE_NAME = "observation.velocity"
EXTRA_FEATURE = FeatureSpecV21(dtype="float32", shape=[3], names=None)


def _value(episode_index: int, frame_index: int, feature_slot: int, dim: int) -> float:
    """Pure closed-form synthetic sensor/action value generator.

    Deterministic in every input; no randomness, no clock. Values are
    rounded to 4 decimal places to keep JSON output compact and stable.
    """
    x = episode_index * 97 + frame_index * 13 + feature_slot * 7 + dim * 3
    return round(math.sin(x) * 10.0, 4)


def _make_frame_data(episode_index: int, frame_index: int, feature_names: List[str]) -> Dict[str, List[float]]:
    data = {}
    for slot, name in enumerate(sorted(feature_names)):
        shape = BASE_FEATURES.get(name, EXTRA_FEATURE).shape
        dims = shape[0]
        data[name] = [_value(episode_index, frame_index, slot, d) for d in range(dims)]
    return data


def _build_frames(actual_lengths: Dict[int, int], feature_names: List[str]) -> List[FrameV21]:
    frames = []
    for ep_idx in sorted(actual_lengths):
        for f_idx in range(actual_lengths[ep_idx]):
            frames.append(
                FrameV21(
                    episode_index=ep_idx,
                    frame_index=f_idx,
                    timestamp=round(f_idx / FPS, 4),
                    data=_make_frame_data(ep_idx, f_idx, feature_names),
                )
            )
    return frames


def _compute_stats(frames: List[FrameV21], feature_names: List[str]) -> Dict[str, FeatureStatsV21]:
    stats: Dict[str, FeatureStatsV21] = {}
    for name in sorted(feature_names):
        samples: List[List[float]] = [f.data[name] for f in frames if name in f.data]
        if not samples:
            continue  # declared-but-unpopulated features get no stats entry
        dims = len(samples[0])
        mins, maxs, means, stds = [], [], [], []
        for d in range(dims):
            col = [s[d] for s in samples]
            n = len(col)
            mn, mx = min(col), max(col)
            mean = sum(col) / n
            var = sum((v - mean) ** 2 for v in col) / n
            mins.append(round(mn, 4))
            maxs.append(round(mx, 4))
            means.append(round(mean, 4))
            stds.append(round(math.sqrt(var), 4))
        stats[name] = FeatureStatsV21(
            min=mins, max=maxs, mean=means, std=stds, count=len(samples)
        )
    return stats


def _build_episodes(declared_lengths: Dict[int, int]) -> List[EpisodeV21]:
    return [
        EpisodeV21(
            episode_index=ep_idx,
            length=declared_lengths[ep_idx],
            tasks=list(EPISODE_TASKS[ep_idx]),
        )
        for ep_idx in sorted(declared_lengths)
    ]


def generate_clean() -> DatasetBundleV21:
    feature_names = list(BASE_FEATURES.keys())
    frames = _build_frames(CLEAN_ACTUAL_LENGTHS, feature_names)
    episodes = _build_episodes(CLEAN_DECLARED_LENGTHS)
    stats = _compute_stats(frames, feature_names)
    info = DatasetInfoV21(
        codebase_version=CODEBASE_VERSION_V21,
        robot_type="synthetic_arm_v0",
        fps=FPS,
        features=dict(BASE_FEATURES),
        total_episodes=len(episodes),
        total_frames=sum(CLEAN_ACTUAL_LENGTHS.values()),
        total_tasks=len(TASKS),
        chunks_size=CHUNKS_SIZE,
    )
    return DatasetBundleV21(info=info, tasks=list(TASKS), episodes=episodes, frames=frames, stats=stats)


def generate_broken() -> DatasetBundleV21:
    # Declared features include the extra, never-populated feature.
    declared_features = dict(BASE_FEATURES)
    declared_features[EXTRA_FEATURE_NAME] = EXTRA_FEATURE
    # Frame data is only ever built from the base (populated) features.
    populated_feature_names = list(BASE_FEATURES.keys())
    frames = _build_frames(BROKEN_ACTUAL_LENGTHS, populated_feature_names)
    episodes = _build_episodes(BROKEN_DECLARED_LENGTHS)
    stats = _compute_stats(frames, populated_feature_names)
    info = DatasetInfoV21(
        codebase_version=CODEBASE_VERSION_V21,
        robot_type="synthetic_arm_v0",
        fps=FPS,
        features=declared_features,
        total_episodes=len(episodes),
        # total_frames mirrors the (wrong) declared episode lengths, exactly
        # as a real careless v2.1 writer might, so the mismatch survives
        # into meta/info.json too.
        total_frames=sum(BROKEN_DECLARED_LENGTHS.values()),
        total_tasks=len(TASKS),
        chunks_size=CHUNKS_SIZE,
    )
    return DatasetBundleV21(info=info, tasks=list(TASKS), episodes=episodes, frames=frames, stats=stats)


def write_bundle(bundle: DatasetBundleV21, out_dir: str) -> None:
    """Write a DatasetBundleV21 to disk in the documented v2.1 directory
    layout (meta/*.json(l) + data/chunk-000/episode_XXXXXX.json)."""
    ensure_dir(out_dir)
    meta_dir = os.path.join(out_dir, "meta")
    data_dir = os.path.join(out_dir, "data", "chunk-000")
    ensure_dir(meta_dir)
    ensure_dir(data_dir)

    info = bundle.info
    write_json(
        os.path.join(meta_dir, "info.json"),
        {
            "codebase_version": info.codebase_version,
            "robot_type": info.robot_type,
            "fps": info.fps,
            "features": {
                name: {"dtype": spec.dtype, "shape": spec.shape, "names": spec.names}
                for name, spec in info.features.items()
            },
            "total_episodes": info.total_episodes,
            "total_frames": info.total_frames,
            "total_tasks": info.total_tasks,
            "chunks_size": info.chunks_size,
        },
    )

    write_jsonl(
        os.path.join(meta_dir, "tasks.jsonl"),
        [{"task_index": t.task_index, "task": t.task} for t in bundle.tasks],
    )

    write_jsonl(
        os.path.join(meta_dir, "episodes.jsonl"),
        [
            {"episode_index": e.episode_index, "length": e.length, "tasks": e.tasks}
            for e in bundle.episodes
        ],
    )

    write_json(
        os.path.join(meta_dir, "stats.json"),
        {
            name: {
                "min": s.min,
                "max": s.max,
                "mean": s.mean,
                "std": s.std,
                "count": s.count,
            }
            for name, s in bundle.stats.items()
        },
    )

    frames_by_episode: Dict[int, List[FrameV21]] = {}
    for f in bundle.frames:
        frames_by_episode.setdefault(f.episode_index, []).append(f)

    for ep_idx, ep_frames in sorted(frames_by_episode.items()):
        ep_frames = sorted(ep_frames, key=lambda f: f.frame_index)
        write_json(
            os.path.join(data_dir, "episode_%06d.json" % ep_idx),
            [
                {
                    "episode_index": f.episode_index,
                    "frame_index": f.frame_index,
                    "timestamp": f.timestamp,
                    "data": f.data,
                }
                for f in ep_frames
            ],
        )
