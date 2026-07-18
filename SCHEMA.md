# Schema: LeRobot dataset v2.1 vs v3 (documented, synthetic model)

> **Honesty note, read first:** everything in this document describes a
> *model* of the LeRobot dataset format built from publicly available
> documentation of the format, for the purpose of building a
> dependency-free demo. It has **not** been generated from, or checked
> against, a real LeRobot dataset checkout on disk. Field names, file
> layout, and the exact v2.1 -> v3 differences in the real project may
> differ from what's written here. Treat this as "a reasonable, testable
> approximation of the documented shape," not as a verified spec. Before
> using this tool against a real dataset, diff this document against the
> actual `meta/info.json` (etc.) produced by your LeRobot version.

## Why this exists

LeRobot dataset releases have been migrating from a v2.1 on-disk layout to
a v3 layout. Anyone sitting on a v2.1 dataset needs to migrate it, and
wants to know the migration didn't silently drop or corrupt anything. This
tool models both layouts, migrates one to the other, and validates the
result — using synthetic data so the whole thing runs with zero
dependencies and zero network access.

## v2.1 layout (as modeled here)

```
<dataset_root>/
  meta/
    info.json        # dataset-level metadata (see below)
    tasks.jsonl       # one JSON object per line: {task_index, task}
    episodes.jsonl     # one JSON object per line: {episode_index, length, tasks}
    stats.json          # {feature_name: {min, max, mean, std, count}}
  data/
    chunk-000/
      episode_000000.json   # list of frame rows for episode 0 (stand-in for .parquet)
      episode_000001.json
      ...
```

`meta/info.json`:

```json
{
  "codebase_version": "v2.1",
  "robot_type": "synthetic_arm_v0",
  "fps": 10,
  "features": {
    "observation.state": {"dtype": "float32", "shape": [4], "names": null},
    "action": {"dtype": "float32", "shape": [2], "names": null}
  },
  "total_episodes": 3,
  "total_frames": 15,
  "total_tasks": 2,
  "chunks_size": 1000
}
```

Frame rows (one JSON object per row in each `episode_XXXXXX.json` file):

```json
{"episode_index": 0, "frame_index": 0, "timestamp": 0.0, "data": {"observation.state": [..], "action": [..]}}
```

## v3 layout (as modeled here)

```
<dataset_root>/
  meta/
    info.json         # chunks_size -> chunk_size; features gain feature_index + required names
    tasks.json         # task_index -> index; JSON array instead of JSONL
    episodes.json        # episode_index -> index; length -> num_frames; adds frame_start_index / frame_end_index
    stats.json            # count -> num_samples
  data/
    episode_000000.json   # per-episode frame rows; chunk-NNN nesting dropped
    episode_000001.json
    ...
```

`meta/info.json`:

```json
{
  "codebase_version": "v3.0",
  "robot_type": "synthetic_arm_v0",
  "fps": 10,
  "features": {
    "observation.state": {"dtype": "float32", "shape": [4], "names": ["dim_0","dim_1","dim_2","dim_3"], "feature_index": 1},
    "action": {"dtype": "float32", "shape": [2], "names": ["dim_0","dim_1"], "feature_index": 0}
  },
  "total_episodes": 3,
  "total_frames": 15,
  "total_tasks": 2,
  "chunk_size": 1000
}
```

## Field-by-field mapping (implemented in `migrate/transform.py`)

| v2.1 field | v3 field | Rule |
|---|---|---|
| `info.chunks_size` | `info.chunk_size` | renamed |
| `info.codebase_version` | `info.codebase_version` | bumped to `"v3.0"` |
| `features[*].names == null` | `features[*].names` | synthesized as `["dim_0", "dim_1", ...]` from `shape` when null |
| `features[*]` | `features[*].feature_index` | new: 0-based index, features enumerated in sorted-name order |
| `tasks[*].task_index` | `tasks[*].index` | renamed |
| `episodes[*].episode_index` | `episodes[*].index` | renamed |
| `episodes[*].length` | `episodes[*].num_frames` | renamed |
| *(none)* | `episodes[*].frame_start_index` / `frame_end_index` | new: cumulative offset pair over episodes in index order, computed from `num_frames` |
| `stats[feature].count` | `stats[feature].num_samples` | renamed |
| `stats[feature].{min,max,mean,std}` | same | unchanged |
| `data/chunk-NNN/episode_X.json` frame rows | `data/episode_X.json` frame rows | unchanged per-row content; chunk directory nesting dropped |

Every rule above is implemented as its own function in `migrate/transform.py`
with a docstring explaining exactly what it does and why. None of the
rules repair inconsistent input data (e.g. a wrong declared episode
length) — they carry it through unchanged, on the principle that migration
should not silently "fix" what it didn't write. Catching that class of
problem is `migrate/validate.py`'s job.

## What validation checks (implemented in `migrate/validate.py`)

- `frame_count_preserved` — declared `num_frames` per episode matches
  actual frame rows present.
- `no_dropped_features` — feature key set unchanged by migration.
- `feature_populated_in_frames` — every declared feature appears in at
  least one frame's data.
- `metadata_integrity` — `total_episodes` / `total_frames` / `total_tasks`
  match actual content.
- `index_continuity` — `frame_start_index` / `frame_end_index` offsets are
  contiguous and gapless across episodes.
- `episode_not_dropped` / `task_not_dropped` — every v2.1 episode/task is
  present in the v3 output.
- `stats_consistency` — migrated stats values match the v2.1 source
  (modulo the `count` -> `num_samples` rename); features with no v2.1
  stats entry are reported `unverified`, not `pass`/`fail`.
