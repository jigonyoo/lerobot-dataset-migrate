"""Dataclasses modeling the (publicly documented, synthetic) LeRobot dataset
v2.1 and v3 layouts.

IMPORTANT HONESTY NOTE (see README.md / SCHEMA.md for the full statement):
These classes model the *publicly documented* structure of LeRobot dataset
releases as understood at the time this tool was written. They are a
synthetic approximation used to build a dependency-free, testable migration
and validation demo -- they are not generated from, or verified against, a
real LeRobot dataset checkout. Field names and structure here should be
checked against an actual v2.1 / v3 dataset before this tool is trusted for
production migration work. Parquet/arrow files are modeled as plain JSON.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


# ---------------------------------------------------------------------------
# v2.1 model
# ---------------------------------------------------------------------------

@dataclass
class FeatureSpecV21:
    dtype: str
    shape: List[int]
    names: Optional[List[str]] = None


@dataclass
class DatasetInfoV21:
    codebase_version: str
    robot_type: str
    fps: int
    features: Dict[str, FeatureSpecV21]
    total_episodes: int
    total_frames: int
    total_tasks: int
    chunks_size: int


@dataclass
class TaskV21:
    task_index: int
    task: str


@dataclass
class EpisodeV21:
    episode_index: int
    length: int
    tasks: List[str]


@dataclass
class FrameV21:
    episode_index: int
    frame_index: int
    timestamp: float
    data: Dict[str, List[float]]


@dataclass
class FeatureStatsV21:
    min: List[float]
    max: List[float]
    mean: List[float]
    std: List[float]
    count: int


@dataclass
class DatasetBundleV21:
    """Everything read from (or written to) a v2.1 dataset directory."""

    info: DatasetInfoV21
    tasks: List[TaskV21]
    episodes: List[EpisodeV21]
    frames: List[FrameV21]
    stats: Dict[str, FeatureStatsV21]


# ---------------------------------------------------------------------------
# v3 model
# ---------------------------------------------------------------------------

@dataclass
class FeatureSpecV3:
    dtype: str
    shape: List[int]
    names: List[str]
    feature_index: int


@dataclass
class DatasetInfoV3:
    codebase_version: str
    robot_type: str
    fps: int
    features: Dict[str, FeatureSpecV3]
    total_episodes: int
    total_frames: int
    total_tasks: int
    chunk_size: int


@dataclass
class TaskV3:
    index: int
    task: str


@dataclass
class EpisodeV3:
    index: int
    num_frames: int
    tasks: List[str]
    frame_start_index: int
    frame_end_index: int


@dataclass
class FrameV3:
    episode_index: int
    frame_index: int
    timestamp: float
    data: Dict[str, List[float]]


@dataclass
class FeatureStatsV3:
    min: List[float]
    max: List[float]
    mean: List[float]
    std: List[float]
    num_samples: int


@dataclass
class DatasetBundleV3:
    """Everything written to a v3 dataset directory."""

    info: DatasetInfoV3
    tasks: List[TaskV3]
    episodes: List[EpisodeV3]
    frames: List[FrameV3]
    stats: Dict[str, FeatureStatsV3] = field(default_factory=dict)
