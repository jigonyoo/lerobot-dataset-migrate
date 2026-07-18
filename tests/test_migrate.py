"""Unit tests for the v2.1 -> v3 migration and validation toolkit.

Run with:  python3 -m unittest discover -s tests -v
(run from the repository root so `migrate` and `data` are importable)
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from data.generate_v21 import generate_broken, generate_clean, write_bundle
from migrate.read_v21 import read_dataset
from migrate.report import checks_to_csv_rows, episode_manifest_rows, render_markdown
from migrate.run import migrate_and_validate, write_v3_bundle
from migrate.transform import migrate_bundle
from migrate.util import md5_of_dir, safe_rmtree
from migrate.validate import run_all_checks


class TestGenerateAndRead(unittest.TestCase):
    def test_generate_clean_bundle_structure(self):
        bundle = generate_clean()
        self.assertEqual(len(bundle.episodes), 3)
        self.assertEqual(bundle.info.total_episodes, 3)
        self.assertEqual(len(bundle.frames), sum(e.length for e in bundle.episodes))
        self.assertIn("observation.state", bundle.info.features)

    def test_generate_broken_has_planted_frame_count_mismatch(self):
        bundle = generate_broken()
        ep1 = next(e for e in bundle.episodes if e.episode_index == 1)
        actual = len([f for f in bundle.frames if f.episode_index == 1])
        self.assertNotEqual(ep1.length, actual)

    def test_generate_broken_has_planted_missing_feature(self):
        bundle = generate_broken()
        declared = set(bundle.info.features.keys())
        populated = set()
        for f in bundle.frames:
            populated.update(f.data.keys())
        self.assertTrue(declared - populated, "expected at least one declared-but-unpopulated feature")

    def test_read_v21_round_trip(self):
        tmp = tempfile.mkdtemp(prefix="lerobot_v21_")
        try:
            original = generate_clean()
            write_bundle(original, tmp)
            read_back = read_dataset(tmp)
            self.assertEqual(read_back.info.total_frames, original.info.total_frames)
            self.assertEqual(len(read_back.frames), len(original.frames))
            self.assertEqual(set(read_back.info.features.keys()), set(original.info.features.keys()))
            self.assertEqual(len(read_back.tasks), len(original.tasks))
        finally:
            safe_rmtree(tmp)


class TestTransformRules(unittest.TestCase):
    def setUp(self):
        self.v21 = generate_clean()
        self.v3 = migrate_bundle(self.v21)

    def test_rule1_dataset_info_renamed_and_bumped(self):
        self.assertEqual(self.v3.info.chunk_size, self.v21.info.chunks_size)
        self.assertNotEqual(self.v3.info.codebase_version, self.v21.info.codebase_version)
        self.assertTrue(self.v3.info.codebase_version.startswith("v3"))

    def test_rule2_features_have_index_and_names(self):
        for name, spec in self.v3.info.features.items():
            self.assertIsInstance(spec.feature_index, int)
            self.assertIsNotNone(spec.names)
            self.assertEqual(len(spec.names), spec.shape[0])
        indices = sorted(spec.feature_index for spec in self.v3.info.features.values())
        self.assertEqual(indices, list(range(len(self.v3.info.features))))

    def test_rule3_tasks_index_renamed(self):
        v21_by_text = {t.task: t.task_index for t in self.v21.tasks}
        for t in self.v3.tasks:
            self.assertEqual(v21_by_text[t.task], t.index)

    def test_rule4_episodes_renamed_and_offsets_cumulative(self):
        episodes = sorted(self.v3.episodes, key=lambda e: e.index)
        running = 0
        for ep in episodes:
            self.assertEqual(ep.frame_start_index, running)
            self.assertEqual(ep.frame_end_index, running + ep.num_frames)
            running = ep.frame_end_index
        v21_lengths = {e.episode_index: e.length for e in self.v21.episodes}
        for ep in episodes:
            self.assertEqual(ep.num_frames, v21_lengths[ep.index])

    def test_rule5_frames_copied_unchanged(self):
        v21_map = {(f.episode_index, f.frame_index): f.data for f in self.v21.frames}
        for f in self.v3.frames:
            self.assertEqual(f.data, v21_map[(f.episode_index, f.frame_index)])
        self.assertEqual(len(self.v3.frames), len(self.v21.frames))

    def test_rule5_frame_copy_is_a_deep_copy(self):
        v3_frame = self.v3.frames[0]
        original_value = list(v3_frame.data[list(v3_frame.data.keys())[0]])
        key = list(v3_frame.data.keys())[0]
        v3_frame.data[key][0] = 999999.0
        v21_frame = next(
            f for f in self.v21.frames if f.episode_index == v3_frame.episode_index and f.frame_index == v3_frame.frame_index
        )
        self.assertNotEqual(v21_frame.data[key][0], 999999.0)
        self.assertEqual(v21_frame.data[key][0], original_value[0])

    def test_rule6_stats_renamed_count_to_num_samples(self):
        for name, s in self.v21.stats.items():
            v3_s = self.v3.stats[name]
            self.assertEqual(v3_s.num_samples, s.count)
            self.assertEqual(v3_s.min, s.min)
            self.assertEqual(v3_s.max, s.max)


class TestValidationOnClean(unittest.TestCase):
    def setUp(self):
        self.v21 = generate_clean()
        self.v3, self.checks = migrate_and_validate(self.v21)
        self.by_name = {c.name: c for c in self.checks}

    def test_frame_count_preserved_passes(self):
        self.assertEqual(self.by_name["frame_count_preserved"].status, "pass")

    def test_no_dropped_features_passes(self):
        self.assertEqual(self.by_name["no_dropped_features"].status, "pass")

    def test_feature_populated_passes(self):
        self.assertEqual(self.by_name["feature_populated_in_frames"].status, "pass")

    def test_metadata_integrity_passes(self):
        self.assertEqual(self.by_name["metadata_integrity"].status, "pass")

    def test_index_continuity_passes(self):
        r = self.by_name["index_continuity"]
        self.assertEqual(r.status, "pass")
        self.assertEqual(r.evidence["final_offset"], len(self.v3.frames))

    def test_episode_and_task_not_dropped_pass(self):
        self.assertEqual(self.by_name["episode_not_dropped"].status, "pass")
        self.assertEqual(self.by_name["task_not_dropped"].status, "pass")

    def test_stats_consistency_passes(self):
        self.assertEqual(self.by_name["stats_consistency"].status, "pass")

    def test_all_checks_pass_on_clean_dataset(self):
        fails = [c.name for c in self.checks if c.status == "fail"]
        self.assertEqual(fails, [])


class TestValidationOnBroken(unittest.TestCase):
    def setUp(self):
        self.v21 = generate_broken()
        self.v3, self.checks = migrate_and_validate(self.v21)
        self.by_name = {c.name: c for c in self.checks}

    def test_broken_frame_count_mismatch_detected(self):
        r = self.by_name["frame_count_preserved"]
        self.assertEqual(r.status, "fail")
        mismatches = r.evidence["mismatches"]
        self.assertTrue(any(m["episode_index"] == 1 for m in mismatches))

    def test_broken_missing_feature_detected(self):
        r = self.by_name["feature_populated_in_frames"]
        self.assertEqual(r.status, "fail")
        self.assertIn("observation.velocity", r.evidence["unpopulated_features"])

    def test_broken_metadata_integrity_also_fails(self):
        # total_frames in info.json mirrors the wrong declared lengths.
        self.assertEqual(self.by_name["metadata_integrity"].status, "fail")

    def test_broken_index_continuity_still_passes(self):
        # The offsets are self-consistent even though the underlying counts
        # are wrong -- continuity of structure is a distinct property from
        # correctness of the declared counts.
        self.assertEqual(self.by_name["index_continuity"].status, "pass")

    def test_broken_stats_consistency_unverified_for_missing_feature(self):
        r = self.by_name["stats_consistency"]
        self.assertIn(r.status, ("unverified", "fail"))
        if r.status == "unverified":
            self.assertIn("observation.velocity", r.evidence["unverifiable_features"])


class TestNoSilentDrops(unittest.TestCase):
    def test_migration_never_drops_episode_clean(self):
        v21 = generate_clean()
        v3 = migrate_bundle(v21)
        self.assertEqual({e.episode_index for e in v21.episodes}, {e.index for e in v3.episodes})

    def test_migration_never_drops_episode_broken(self):
        v21 = generate_broken()
        v3 = migrate_bundle(v21)
        self.assertEqual({e.episode_index for e in v21.episodes}, {e.index for e in v3.episodes})

    def test_migration_never_drops_feature_or_frame(self):
        for v21 in (generate_clean(), generate_broken()):
            v3 = migrate_bundle(v21)
            self.assertEqual(set(v21.info.features.keys()), set(v3.info.features.keys()))
            self.assertEqual(len(v21.frames), len(v3.frames))


class TestReportRendering(unittest.TestCase):
    def test_markdown_report_has_required_sections(self):
        v21 = generate_clean()
        v3, checks = migrate_and_validate(v21)
        md = render_markdown("clean_test", checks, {"episodes_migrated": len(v3.episodes)})
        for heading in ("Confirmed preserved", "Likely issues", "Unverified", "Additional data needed"):
            self.assertIn(heading, md)
        self.assertIn("Validation result: PASS", md)

    def test_markdown_report_reflects_failures(self):
        v21 = generate_broken()
        v3, checks = migrate_and_validate(v21)
        md = render_markdown("broken_test", checks, {"episodes_migrated": len(v3.episodes)})
        self.assertIn("Validation result: FAIL", md)

    def test_csv_rows_have_expected_keys(self):
        v21 = generate_clean()
        v3, checks = migrate_and_validate(v21)
        rows = checks_to_csv_rows("clean_test", checks)
        self.assertEqual(len(rows), len(checks))
        for row in rows:
            self.assertEqual(set(row.keys()), {"dataset", "check_name", "status", "detail", "evidence"})

    def test_episode_manifest_rows_cover_every_episode(self):
        v21 = generate_clean()
        v3, _ = migrate_and_validate(v21)
        rows = episode_manifest_rows(v21, v3)
        self.assertEqual(len(rows), len(v21.episodes))
        for row in rows:
            self.assertIn("v21_declared_length", row)
            self.assertIn("v3_frame_end_index", row)


class TestDeterminism(unittest.TestCase):
    def test_full_pipeline_is_byte_identical_across_runs(self):
        dir_a = tempfile.mkdtemp(prefix="lerobot_v3_a_")
        dir_b = tempfile.mkdtemp(prefix="lerobot_v3_b_")
        try:
            v21_a = generate_clean()
            v3_a = migrate_bundle(v21_a)
            write_v3_bundle(v3_a, dir_a)

            v21_b = generate_clean()
            v3_b = migrate_bundle(v21_b)
            write_v3_bundle(v3_b, dir_b)

            self.assertEqual(md5_of_dir(dir_a), md5_of_dir(dir_b))
        finally:
            safe_rmtree(dir_a)
            safe_rmtree(dir_b)

    def test_v21_write_is_byte_identical_across_runs(self):
        dir_a = tempfile.mkdtemp(prefix="lerobot_v21_a_")
        dir_b = tempfile.mkdtemp(prefix="lerobot_v21_b_")
        try:
            write_bundle(generate_broken(), dir_a)
            write_bundle(generate_broken(), dir_b)
            self.assertEqual(md5_of_dir(dir_a), md5_of_dir(dir_b))
        finally:
            safe_rmtree(dir_a)
            safe_rmtree(dir_b)


class TestRunPipelineEndToEnd(unittest.TestCase):
    def test_migrate_and_validate_and_write_end_to_end(self):
        tmp = tempfile.mkdtemp(prefix="lerobot_e2e_")
        try:
            v21 = generate_clean()
            v3, checks = migrate_and_validate(v21)
            write_v3_bundle(v3, tmp)
            self.assertTrue(os.path.isfile(os.path.join(tmp, "meta", "info.json")))
            self.assertTrue(os.path.isfile(os.path.join(tmp, "meta", "episodes.json")))
            episode_files = [
                p for p in os.listdir(os.path.join(tmp, "data")) if p.startswith("episode_")
            ]
            self.assertEqual(len(episode_files), len(v21.episodes))
            self.assertEqual([c.status for c in checks].count("fail"), 0)
        finally:
            safe_rmtree(tmp)


if __name__ == "__main__":
    unittest.main()
