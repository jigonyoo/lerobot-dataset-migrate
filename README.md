# LeRobot Dataset v2.1 -> v3 Migration + Validation

Migrates a LeRobot dataset from the v2.1 on-disk layout to the v3 layout and
then proves the migration held: it reads a v2.1 directory into a typed
model, transforms it through explicit, documented field/structure mapping
rules, and validates with measured checks -- frame counts preserved, no
dropped features/episodes/tasks, metadata counters consistent, index offsets
contiguous, stats carried through correctly -- before writing a Markdown
migration report and a CSV validation manifest. One command runs it end to
end against a small synthetic dataset and a second "broken" dataset with
planted issues, so the validator is shown catching problems instead of
always saying "looks fine." It works from the publicly documented v2.1 and
v3 layouts modeled in `SCHEMA.md` and a synthetic generator, so treat it as
a well-tested reference implementation of a plausible mapping, not a drop-in
production migrator.

## Measured on a real dataset

The migration model above is exercised against synthetic fixtures. On
2026-08-16 the metadata layer was additionally run against a **real** LeRobot
v2.1 dataset published on the Hub -- `lerobot/pusht` at revision `v2.1`:

```
$ python3 check_hub_dataset.py <dataset-root>
  codebase_version : v2.1
  declared         : 206 episodes / 25650 frames / 1 tasks / 11 features

  [PASS] declared_episode_count              info.total_episodes matches the episode records
  [PASS] declared_frame_total                info.total_frames equals the sum of episode lengths
  [PASS] declared_task_count                 info.total_tasks matches meta/tasks.jsonl
  [PASS] episode_index_continuity            episode indices are contiguous from 0
  [PASS] stats_counts_match_episode_lengths  every episode's statistics count equals its declared length
  [PASS] every_feature_has_stats             every declared feature has populated statistics
  [PASS] all_features_aggregated             every feature's per-episode statistics combined cleanly
  [----] frame_count_preserved   frame rows were not read (Parquet); metadata-level run
  [----] feature_populated       "
  [----] metadata_integrity      "
  [----] index_continuity        "

  pass=7 fail=0 unverified=4
```

Three things the synthetic fixtures could not have taught, all found by that
first real run and all fixed before anything shipped:

1. **`observation.image` statistics are nested `[3,1,1]`**, not a flat vector.
   Aggregation now preserves whatever nesting the source had.
2. **`next.done` and `next.success` are boolean features**, so their `min`/`max`
   arrive as `false`/`true`.
3. **One unreadable feature used to kill the whole run.** It no longer does:
   the feature is reported as un-aggregated and the other ten are still audited.
   Structural damage to the file itself still stops the run.

### What a metadata-level run does and does not claim

Real v2.1 stores frame rows as Parquet and this package reads no Parquet, so
the four frame-level checks are reported `unverified` **with their reason**
rather than approximated. A metadata pass means *the dataset's own bookkeeping
is self-consistent* -- two independently written files agreeing about the same
episodes. It does not mean the frame data is intact. Those are different
claims and this tool does not blur them.

The check worth singling out is `stats_counts_match_episode_lengths`:
`meta/episodes.jsonl` and `meta/episodes_stats.jsonl` are written by different
parts of the pipeline, so a disagreement between them means one is wrong --
which is the shape of the episode/frame corruption reported upstream as
LeRobot issue #2401.

**Who wrote this:** a data/automation engineer, not a robot-runtime or
ML-research engineer. This is a **dataset format migration and validation
tool** — the kind of infrastructure/data-engineering work that sits
alongside robotics ML work, not the ML work itself. There is no model
training, no policy inference, and no robot control code anywhere in this
repository.

## What this is

LeRobot dataset releases have been migrating from a v2.1 on-disk layout to
a v3 layout. This tool:

1. Reads a v2.1-style dataset directory into a typed model
   (`migrate/read_v21.py`, `migrate/model.py`).
2. Transforms it into a v3-style layout via a set of explicit, documented
   field/structure mapping rules (`migrate/transform.py`).
3. Validates the migration with measured checks — frame counts preserved,
   no dropped features/episodes/tasks, metadata counters consistent, index
   offsets contiguous, stats carried through correctly
   (`migrate/validate.py`).
4. Writes a Markdown migration report and a CSV validation manifest
   (`migrate/report.py`).

Run `python3 run_demo.py` to see it end to end against a small synthetic
dataset, including a second "broken" dataset with planted issues (a
frame-count mismatch and a declared-but-unpopulated feature) to prove the
validator actually catches problems instead of always saying "looks fine."

## CRITICAL honesty statement

**This tool does not ship or require a real LeRobot dataset.** It works
from:

- The **publicly documented** v2.1 and v3 LeRobot dataset layouts, as
  modeled in `SCHEMA.md`.
- A **synthetic** dataset generator (`data/generate_v21.py`) that produces
  a small, deterministic, fake dataset following that documented shape.

**The exact on-disk schema of a real v2.1 or v3 LeRobot dataset may differ
from the model in `SCHEMA.md`.** Field names, file layout, and edge cases
in the real format were not verified against an actual dataset checkout
for this project. **Before using this tool on a real dataset, validate the
schema mapping in `SCHEMA.md` and `migrate/transform.py` against a real
v2.1 and v3 dataset pair.** Treat this as a well-tested reference
implementation of a plausible mapping, not a drop-in production migrator.

## Quickstart

```bash
python3 run_demo.py
python3 -m unittest discover -s tests -v
```

No pip installs needed — everything is Python 3 standard library. No
network access is used or required anywhere in this repository.

### Docker

```bash
docker compose up --build
```

`docker-compose.yml` runs with `network_mode: none` — the container has no
network access at all, which is possible only because this tool makes zero
outbound calls.

## Repository layout

```
migrate/
  model.py        # dataclasses for the v2.1 and v3 layouts
  read_v21.py       # read a v2.1 dataset directory into the model
  transform.py       # v2.1 -> v3 mapping rules (each one documented)
  validate.py          # post-migration validation checks
  report.py             # Markdown report + CSV manifest rendering
  run.py                  # write a v3 bundle to disk; orchestrate migrate+validate
  util.py                   # deterministic JSON I/O, directory hashing
data/
  generate_v21.py    # deterministic synthetic v2.1 dataset generator (clean + broken variants)
tests/
  test_migrate.py      # 30+ unittest tests
run_demo.py               # end-to-end demo; writes sample_output/
SCHEMA.md                   # documented v2.1 vs v3 layout + full field mapping
sample_output/                # generated by run_demo.py
```

## Why parquet/arrow are modeled as JSON

The real LeRobot format stores frame data in parquet files (and video in
mp4). Reading/writing parquet normally means depending on `pyarrow` or
`pandas`; reading video means `opencv`/`ffmpeg` bindings. This sample
deliberately avoids all of that so it:

- Has **zero third-party dependencies** — `python3 run_demo.py` works with
  a bare Python 3 interpreter.
- Runs with **no network access** — no pip install step, no model
  downloads.
- Stays **fully deterministic** and fast enough to unit test thoroughly.

The trade-off, stated plainly: this tool's I/O layer does not exercise
real parquet/arrow reading or video decoding at all. If you adopt the
mapping logic in `migrate/transform.py` against a real dataset, the file
I/O layer (`read_v21.py` / `run.py`'s write functions) needs to be
replaced with real parquet/arrow (and possibly video) handling — the
mapping *rules* should carry over conceptually, but the *code* that reads
and writes files will not.

## Determinism

Every value produced anywhere in this repository — synthetic sensor/action
values, stats, reports, CSVs — is derived from closed-form arithmetic or
direct aggregation of upstream data. There is no use of `random` with
system entropy, no wall-clock timestamps embedded in any output file, and
all JSON output uses `sort_keys=True`. Running `python3 run_demo.py` twice
produces byte-identical files in `sample_output/` (verified by
`tests/test_migrate.py`'s `TestDeterminism` cases, which md5-hash entire
output directory trees and assert equality).

## Limitations

- **Synthetic schema, not a verified one.** The v2.1/v3 layouts modeled
  here come from publicly documented structure, not from inspecting a real
  dataset checkout. Validate `SCHEMA.md` against a real dataset before
  production use.
- **Parquet/arrow are modeled as JSON.** No real parquet reading/writing,
  no real video decoding. A production version needs a real I/O layer.
- **No sensor/action semantic judgment.** This tool checks structural and
  numeric integrity of the *migration* (counts, keys, offsets, stats
  values) — it has no opinion on whether the underlying robot data is
  correct, well-calibrated, or high quality. It is a migration + integrity
  tool, not a dataset-quality judge.
- **Small synthetic dataset only.** The demo dataset has 3 episodes and a
  handful of frames — this proves the logic works, it does not demonstrate
  performance at real dataset scale (real LeRobot datasets can have
  thousands of episodes and millions of frames; large-scale performance,
  streaming/chunked processing, and memory behavior on real data are
  unverified here).
- **No robot runtime or ML code.** This is not a policy/model training
  tool, not a robot control tool, and not affiliated with the LeRobot
  project. It's a data engineering utility built around LeRobot's
  publicly documented dataset format.
- **Two planted-issue variants only.** `data/generate_v21.py`'s "broken"
  dataset exercises exactly two failure modes (frame-count mismatch,
  unpopulated feature) to prove the validator works. It is not an
  exhaustive fuzz test of every way a real dataset could be malformed.

## License

MIT. See `LICENSE`.
