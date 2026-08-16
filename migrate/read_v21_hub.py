"""Read the metadata of a **real** LeRobot v2.1 dataset as published on the Hub.

How this differs from ``read_v21``
----------------------------------
``read_v21`` reads the layout described in ``SCHEMA.md``, where frame data is
plain JSON and dataset statistics live in a single ``meta/stats.json``. That
layout is a faithful model of the *documented* v2.1 shape and is what the
synthetic fixtures use.

A real v2.1 dataset (measured against ``lerobot/pusht`` at revision ``v2.1``
on 2026-08-16) differs in exactly two places:

===========================  ==================================  ============
what                         documented / synthetic              real v2.1
===========================  ==================================  ============
dataset info                 ``meta/info.json``                  same
tasks                        ``meta/tasks.jsonl``                same
episodes                     ``meta/episodes.jsonl``             same
statistics                   ``meta/stats.json`` (aggregate)     ``meta/episodes_stats.jsonl`` (per episode)
frame data                   ``data/chunk-*/episode_*.json``     ``data/chunk-*/episode_*.parquet``
===========================  ==================================  ============

This module closes the first difference. It does **not** close the second:
frame rows are not read, so this returns a bundle whose ``frames`` list is
empty. That is a deliberate, declared limitation -- see ``validate_meta`` for
which checks can and cannot be answered from metadata alone.

Standard library only.
"""
from __future__ import annotations

import os
from typing import List

from migrate.hub_stats import aggregate_episode_stats_lenient
from migrate.model import (
    DatasetBundleV21,
    DatasetInfoV21,
    EpisodeV21,
    FeatureSpecV21,
    TaskV21,
)
from migrate.util import read_json, read_jsonl


class HubReadError(Exception):
    pass


def _require(path: str) -> str:
    if not os.path.isfile(path):
        raise HubReadError("expected v2.1 metadata file not found: %s" % path)
    return path


def _meta_dir(root: str) -> str:
    """Accept either the dataset root or a snapshot directory containing it."""
    direct = os.path.join(root, "meta")
    if os.path.isdir(direct):
        return direct
    raise HubReadError("no meta/ directory under %s" % root)


def read_metadata(root: str) -> DatasetBundleV21:
    """Read info, tasks, episodes and aggregated statistics.

    ``frames`` is left empty on purpose. Anything that needs frame rows must
    say so rather than silently treating "no frames" as "zero frames".
    """
    meta_dir = _meta_dir(root)

    info_raw = read_json(_require(os.path.join(meta_dir, "info.json")))
    features = {
        name: FeatureSpecV21(dtype=spec["dtype"], shape=list(spec.get("shape", [])))
        for name, spec in info_raw["features"].items()
    }
    info = DatasetInfoV21(
        codebase_version=info_raw["codebase_version"],
        robot_type=info_raw.get("robot_type") or "",
        fps=int(info_raw["fps"]),
        features=features,
        total_episodes=int(info_raw["total_episodes"]),
        total_frames=int(info_raw["total_frames"]),
        total_tasks=int(info_raw["total_tasks"]),
        chunks_size=int(info_raw.get("chunks_size", 0)),
    )

    tasks_raw = read_jsonl(_require(os.path.join(meta_dir, "tasks.jsonl")))
    tasks = [TaskV21(task_index=t["task_index"], task=t["task"]) for t in tasks_raw]

    episodes_raw = read_jsonl(_require(os.path.join(meta_dir, "episodes.jsonl")))
    episodes = [
        EpisodeV21(
            episode_index=e["episode_index"],
            length=e["length"],
            tasks=list(e.get("tasks", [])),
        )
        for e in episodes_raw
    ]

    stats_path = os.path.join(meta_dir, "episodes_stats.jsonl")
    if os.path.isfile(stats_path):
        episode_stats_rows = read_jsonl(stats_path)
        stats, stats_problems = aggregate_episode_stats_lenient(episode_stats_rows)
    else:
        # Some v2.1 snapshots ship the aggregate file instead. Support both
        # rather than guessing which one a given dataset will have.
        legacy = os.path.join(meta_dir, "stats.json")
        if not os.path.isfile(legacy):
            raise HubReadError(
                "neither meta/episodes_stats.jsonl nor meta/stats.json found under %s"
                % meta_dir
            )
        from migrate.model import FeatureStatsV21

        raw = read_json(legacy)
        stats = {
            name: FeatureStatsV21(
                min=list(s["min"]), max=list(s["max"]),
                mean=list(s["mean"]), std=list(s["std"]), count=s["count"],
            )
            for name, s in raw.items()
        }
        episode_stats_rows = []
        stats_problems = {}

    bundle = DatasetBundleV21(
        info=info, tasks=tasks, episodes=episodes, stats=stats, frames=[]
    )
    # Carried alongside the bundle for the metadata checks; not part of the
    # v2.1 model, so it is attached rather than folded in.
    bundle.episode_stats_rows = episode_stats_rows  # type: ignore[attr-defined]
    bundle.stats_problems = stats_problems  # type: ignore[attr-defined]
    return bundle


def read_episode_stats_rows(root: str) -> List[dict]:
    path = os.path.join(_meta_dir(root), "episodes_stats.jsonl")
    return read_jsonl(path) if os.path.isfile(path) else []
