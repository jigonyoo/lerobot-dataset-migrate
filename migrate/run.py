"""Orchestration: read (or accept) a v2.1 bundle, migrate it to v3, write
the v3 bundle to disk in the documented v3 layout, and run validation.

v3 on-disk layout written here:

    <root>/meta/info.json
    <root>/meta/tasks.json
    <root>/meta/episodes.json
    <root>/meta/stats.json
    <root>/data/episode_XXXXXX.json   (one file per episode; v3 drops the
                                        chunk-NNN subdirectory nesting since
                                        frame_start_index/frame_end_index
                                        now make direct offset addressing
                                        possible without it)
"""
from __future__ import annotations

import os
from typing import Dict, List

from migrate.model import DatasetBundleV21, DatasetBundleV3
from migrate.transform import migrate_bundle
from migrate.util import ensure_dir, write_json
from migrate.validate import CheckResult, run_all_checks


def write_v3_bundle(bundle: DatasetBundleV3, out_dir: str) -> None:
    ensure_dir(out_dir)
    meta_dir = os.path.join(out_dir, "meta")
    data_dir = os.path.join(out_dir, "data")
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
                name: {
                    "dtype": spec.dtype,
                    "shape": spec.shape,
                    "names": spec.names,
                    "feature_index": spec.feature_index,
                }
                for name, spec in info.features.items()
            },
            "total_episodes": info.total_episodes,
            "total_frames": info.total_frames,
            "total_tasks": info.total_tasks,
            "chunk_size": info.chunk_size,
        },
    )

    write_json(
        os.path.join(meta_dir, "tasks.json"),
        [{"index": t.index, "task": t.task} for t in sorted(bundle.tasks, key=lambda t: t.index)],
    )

    write_json(
        os.path.join(meta_dir, "episodes.json"),
        [
            {
                "index": e.index,
                "num_frames": e.num_frames,
                "tasks": e.tasks,
                "frame_start_index": e.frame_start_index,
                "frame_end_index": e.frame_end_index,
            }
            for e in sorted(bundle.episodes, key=lambda e: e.index)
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
                "num_samples": s.num_samples,
            }
            for name, s in bundle.stats.items()
        },
    )

    frames_by_episode: Dict[int, List] = {}
    for f in bundle.frames:
        frames_by_episode.setdefault(f.episode_index, []).append(f)

    for ep_idx, frames in sorted(frames_by_episode.items()):
        frames = sorted(frames, key=lambda f: f.frame_index)
        write_json(
            os.path.join(data_dir, "episode_%06d.json" % ep_idx),
            [
                {
                    "episode_index": f.episode_index,
                    "frame_index": f.frame_index,
                    "timestamp": f.timestamp,
                    "data": f.data,
                }
                for f in frames
            ],
        )


def migrate_and_validate(v21: DatasetBundleV21) -> "tuple[DatasetBundleV3, List[CheckResult]]":
    v3 = migrate_bundle(v21)
    checks = run_all_checks(v21, v3)
    return v3, checks
