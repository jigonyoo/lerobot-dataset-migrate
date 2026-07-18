#!/usr/bin/env python3
"""Demo entry point: migrate the synthetic "clean" v2.1 dataset to v3,
write the v3 output and a migration report, then run validation on both
the clean dataset and a "broken" variant with planted issues to prove the
validator actually catches problems.

Writes sample_output/:
  migration_report.md   - Markdown report for the clean migration + summary
                           of what the broken-dataset run caught
  validation.csv         - one row per check, per dataset (clean + broken)
  migrated_v3/            - the migrated v3 dataset directory (small; this
                             is a tiny synthetic dataset)
  run_summary.txt         - short plain-text pass/fail summary

Safe to re-run: never deletes sample_output/, only overwrites files inside
it (os.makedirs(..., exist_ok=True) + plain file writes). No network
access, no wall-clock timestamps in any written output, so two runs
produce byte-identical files.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.generate_v21 import generate_broken, generate_clean
from migrate.report import checks_to_csv_rows, episode_manifest_rows, render_markdown, write_validation_csv
from migrate.run import migrate_and_validate, write_v3_bundle
from migrate.util import ensure_dir, write_json

HERE = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(HERE, "sample_output")


def main() -> int:
    # Never rmtree/unlink the output dir -- just ensure it exists and
    # overwrite the files we write below.
    ensure_dir(OUTPUT_DIR)

    clean_v21 = generate_clean()
    broken_v21 = generate_broken()

    clean_v3, clean_checks = migrate_and_validate(clean_v21)
    broken_v3, broken_checks = migrate_and_validate(broken_v21)

    migrated_dir = os.path.join(OUTPUT_DIR, "migrated_v3")
    write_v3_bundle(clean_v3, migrated_dir)

    manifest_rows = episode_manifest_rows(clean_v21, clean_v3)
    write_json(os.path.join(migrated_dir, "episode_manifest.json"), manifest_rows)

    migration_meta = {
        "source_codebase_version": clean_v21.info.codebase_version,
        "target_codebase_version": clean_v3.info.codebase_version,
        "episodes_migrated": len(clean_v3.episodes),
        "frames_migrated": len(clean_v3.frames),
        "features_migrated": len(clean_v3.info.features),
        "tasks_migrated": len(clean_v3.tasks),
    }
    report_md = render_markdown("clean_synthetic_v21", clean_checks, migration_meta)

    broken_fail_count = sum(1 for c in broken_checks if c.status == "fail")
    broken_section = [
        "",
        "## Companion run: broken-dataset detection proof",
        "",
        (
            "A second synthetic dataset with two deliberately planted issues "
            "(an episode frame-count mismatch and a declared-but-unpopulated "
            "feature) was migrated and validated using the same pipeline. "
            "%d of %d checks failed on that dataset, confirming the validator "
            "detects problems rather than rubber-stamping every migration. "
            "See validation.csv (dataset=broken_synthetic_v21) for the full "
            "per-check evidence." % (broken_fail_count, len(broken_checks))
        ),
        "",
    ]
    report_md = report_md + "\n".join(broken_section) + "\n"

    with open(os.path.join(OUTPUT_DIR, "migration_report.md"), "w", encoding="utf-8") as f:
        f.write(report_md)

    all_rows = checks_to_csv_rows("clean_synthetic_v21", clean_checks) + checks_to_csv_rows(
        "broken_synthetic_v21", broken_checks
    )
    write_validation_csv(os.path.join(OUTPUT_DIR, "validation.csv"), all_rows)

    clean_pass = sum(1 for c in clean_checks if c.status == "pass")
    clean_fail = sum(1 for c in clean_checks if c.status == "fail")
    clean_unverified = sum(1 for c in clean_checks if c.status == "unverified")
    broken_pass = sum(1 for c in broken_checks if c.status == "pass")
    broken_unverified = sum(1 for c in broken_checks if c.status == "unverified")

    summary_lines = [
        "LeRobot v2.1 -> v3 migration demo run summary",
        "=" * 48,
        "",
        "clean_synthetic_v21:",
        "  episodes=%d frames=%d features=%d tasks=%d"
        % (len(clean_v3.episodes), len(clean_v3.frames), len(clean_v3.info.features), len(clean_v3.tasks)),
        "  checks: pass=%d fail=%d unverified=%d" % (clean_pass, clean_fail, clean_unverified),
        "  overall: %s" % ("PASS" if clean_fail == 0 else "FAIL"),
        "",
        "broken_synthetic_v21 (planted issues, expected to fail):",
        "  checks: pass=%d fail=%d unverified=%d" % (broken_pass, broken_fail_count, broken_unverified),
        "  overall: %s" % ("PASS" if broken_fail_count == 0 else "FAIL (expected)"),
        "",
        "Outputs written to sample_output/:",
        "  migration_report.md",
        "  validation.csv",
        "  migrated_v3/ (meta/, data/, episode_manifest.json)",
        "  run_summary.txt",
        "",
    ]
    with open(os.path.join(OUTPUT_DIR, "run_summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines))

    print("\n".join(summary_lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
