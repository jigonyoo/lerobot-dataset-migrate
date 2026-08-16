#!/usr/bin/env python3
"""Run the metadata-level checks against a real LeRobot v2.1 dataset.

    python3 check_hub_dataset.py <path-to-dataset-root>

The root is the directory containing ``meta/``. Nothing is written and nothing
is downloaded; this only reads.

Exit code is 1 if any check FAILs, 0 otherwise. ``unverified`` never fails the
run -- an unanswered question is not a defect, and pretending otherwise is how
checks get switched off.
"""
from __future__ import annotations

import json
import sys

from migrate.read_v21_hub import HubReadError, read_metadata
from migrate.validate_meta import run_metadata_checks, summarise

MARK = {"pass": "PASS", "fail": "FAIL", "unverified": "----"}


def main(argv):
    if len(argv) != 2:
        print(__doc__.strip())
        return 2
    root = argv[1]
    try:
        bundle = read_metadata(root)
    except HubReadError as exc:
        print("could not read this dataset's metadata:")
        print("   ", exc)
        return 2

    info = bundle.info
    print("dataset: %s" % root)
    print("  codebase_version : %s" % info.codebase_version)
    print("  robot_type       : %s" % (info.robot_type or "(unset)"))
    print("  declared         : %d episodes / %d frames / %d tasks / %d features"
          % (info.total_episodes, info.total_frames, info.total_tasks, len(info.features)))
    print("  episode records  : %d" % len(bundle.episodes))
    print("  features w/ stats: %d" % sum(1 for s in bundle.stats.values() if s.count > 0))
    print()

    results = run_metadata_checks(bundle)
    width = max(len(r.name) for r in results)
    for r in results:
        print("  [%s] %-*s  %s" % (MARK[r.status], width, r.name, r.detail))
        if r.status == "fail" and r.evidence:
            print("         evidence: %s" % json.dumps(r.evidence, default=str)[:300])
    print()

    s = summarise(results)
    print("  pass=%d fail=%d unverified=%d" % (s["pass"], s["fail"], s["unverified"]))
    print()
    print("  This is a METADATA-LEVEL run. It compares the statements the dataset")
    print("  makes about itself. It does not open frame data, so it cannot tell you")
    print("  the frames themselves are intact -- the four checks marked ---- above")
    print("  are the ones that would.")
    return 1 if s["fail"] else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
