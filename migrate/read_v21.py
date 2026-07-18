"""Read a v2.1-layout dataset directory into the DatasetBundleV21 model.

The on-disk layout read here is:

    <root>/meta/info.json
    <root>/meta/tasks.jsonl
    <root>/meta/episodes.jsonl
    <root>/meta/stats.json
    <root>/data/chunk-000/episode_XXXXXX.json   (one file per episode)

This mirrors the documented v2.1 layout, with parquet files stood in for by
plain JSON (see SCHEMA.md). Nothing here does any type coercion beyond what
json.load already gives us -- if a real v2.1 dataset's actual on-disk
encoding differs, this reader will need to change accordingly.
"""
from __future__ import annotations

import glob
import os
from typing import List

from migrate.model import (
    DatasetBundleV21,
    DatasetInfoV21,
    EpisodeV21,
    FeatureSpecV21,
    FeatureStatsV21,
    FrameV21,
    TaskV21,
)
from migrate.util import read_json, read_jsonl


class V21ReadError(Exception):
    """Raised when a v2.1 dataset directory is missing an expected file."""


def _require(path: str) -> str:
    if not os.path.isfile(path):
        raise V21ReadError("expected v2.1 dataset file not found: %s" % path)
    return path


def read_dataset(root: str) -> DatasetBundleV21:
    meta_dir = os.path.join(root, "meta")
    data_dir = os.path.join(root, "data")

    info_raw = read_json(_require(os.path.join(meta_dir, "info.json")))
    features = {
        name: FeatureSpecV21(dtype=spec["dtype"], shape=list(spec["shape"]), names=spec.get("names"))
        for name, spec in info_raw["features"].items()
    }
    info = DatasetInfoV21(
        codebase_version=info_raw["codebase_version"],
        robot_type=info_raw["robot_type"],
        fps=info_raw["fps"],
        features=features,
        total_episodes=info_raw["total_episodes"],
        total_frames=info_raw["total_frames"],
        total_tasks=info_raw["total_tasks"],
        chunks_size=info_raw["chunks_size"],
    )

    tasks_raw = read_jsonl(_require(os.path.join(meta_dir, "tasks.jsonl")))
    tasks = [TaskV21(task_index=t["task_index"], task=t["task"]) for t in tasks_raw]

    episodes_raw = read_jsonl(_require(os.path.join(meta_dir, "episodes.jsonl")))
    episodes = [
        EpisodeV21(episode_index=e["episode_index"], length=e["length"], tasks=list(e["tasks"]))
        for e in episodes_raw
    ]

    stats_raw = read_json(_require(os.path.join(meta_dir, "stats.json")))
    stats = {
        name: FeatureStatsV21(
            min=list(s["min"]), max=list(s["max"]), mean=list(s["mean"]), std=list(s["std"]), count=s["count"]
        )
        for name, s in stats_raw.items()
    }

    frames: List[FrameV21] = []
    episode_files = sorted(glob.glob(os.path.join(data_dir, "chunk-*", "episode_*.json")))
    if not episode_files:
        raise V21ReadError("no episode data files found under %s" % data_dir)
    for path in episode_files:
        rows = read_json(path)
        for row in rows:
            frames.append(
                FrameV21(
                    episode_index=row["episode_index"],
                    frame_index=row["frame_index"],
                    timestamp=row["timestamp"],
                    data=dict(row["data"]),
                )
            )

    return DatasetBundleV21(info=info, tasks=tasks, episodes=episodes, frames=frames, stats=stats)
