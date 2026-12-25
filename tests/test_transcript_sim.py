from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from transcript_sim import Calibration, Config, CourseParameters, GradeScale, PairEffect, TranscriptGenerator, calibrate


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
SCALE = GradeScale(("F", "D", "C", "B", "A"), (0, 1, 2, 3, 4), "D")


class SimulatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fit = calibrate(EXAMPLES / "grade_counts.csv", scale=SCALE)
        cls.plan = EXAMPLES / "courses.csv"
        cls.config = Config(n_terms=6, max_credits=9, p_irregular=0.35, drop_terms=2)

    def test_shared_threshold_fit_and_simulated_margins(self):
        self.assertTrue((np.diff(self.fit.thresholds) > 0).all())
        self.assertAlmostEqual(np.mean([p.mu for p in self.fit.courses.values()]), 0)
        self.assertAlmostEqual(np.mean([np.log(p.sigma) for p in self.fit.courses.values()]), 0)
        pair = PairEffect("COMP101", "MATH101", -0.65)
        generator = TranscriptGenerator(self.plan, self.fit, config=self.config, pair_effects=[pair])
        recentered = generator.recenter(n_students=4000, seed=22)
        self.assertIsNot(recentered, generator)
        cohort = recentered.simulate(6000, seed=23)
        for counts_file in ("grade_counts.csv", "heldout_counts.csv"):
            checked = recentered.compare_distributions(cohort, EXAMPLES / counts_file)
            self.assertEqual(len(checked), 6)
            self.assertTrue((checked.n_simulated > 0).all())
            self.assertLess(checked.wasserstein_points.median(), 0.20)

    def test_reproducibility_and_exact_null(self):
        null = PairEffect("COMP101", "MATH101", 0)
        generator = TranscriptGenerator(self.plan, self.fit, config=self.config, pair_effects=[null])
        one = generator.simulate(100, seed=14)
        generator.simulate(10, seed=15)
        two = generator.simulate(100, seed=14)
        pd.testing.assert_frame_equal(one.transcripts, two.transcripts)
        pd.testing.assert_frame_equal(one.students, two.students)
        pd.testing.assert_frame_equal(one.pair_truth, two.pair_truth)
        self.assertGreater(len(one.pair_truth), 0)
        self.assertTrue(one.pair_truth.effect_points.eq(0).all())
        self.assertTrue(one.transcripts.points.eq(one.transcripts.points_cf).all())

    def test_pair_truth_removes_only_the_named_pair(self):
        first = PairEffect("COMP101", "MATH101", -0.70)
        second = PairEffect("COMP101", "DES101", -0.95)
        config = Config(n_terms=1, max_credits=9)
        def run(effects):
            generator = TranscriptGenerator(self.plan, self.fit, config=config, pair_effects=effects)
            return generator.simulate(100, seed=3)

        combined, none, second_only = run([first, second]), run([]), run([second])
        keys = ["student", "term", "course"]
        pd.testing.assert_series_equal(combined.transcripts.set_index(keys).points_cf,
                                       none.transcripts.set_index(keys).points, check_names=False)
        truth = combined.pair_truth[combined.pair_truth.course_b == "MATH101"].set_index(keys)
        reference = second_only.transcripts.set_index(keys).loc[truth.index, "points"]
        pd.testing.assert_series_equal(truth.points_cf_pair, reference, check_names=False)
        self.assertLess(truth.effect_points.mean(), 0)

    def test_load_contrast_keeps_the_pair_shift(self):
        pair = PairEffect("COMP101", "MATH101", -0.65)
        config = Config(n_terms=1, max_credits=9, gamma=-0.75, load_ref=2)
        with_load = TranscriptGenerator(self.plan, self.fit, config=config, pair_effects=[pair])
        no_load = TranscriptGenerator(self.plan, self.fit, config=replace(config, gamma=0), pair_effects=[pair])
        rows = with_load.simulate(200, seed=8).transcripts
        reference = no_load.simulate(200, seed=8).transcripts
        pd.testing.assert_series_equal(rows.points_cf_load, reference.points, check_names=False)
        self.assertTrue(rows.points.le(rows.points_cf_load).all())
        self.assertLess(rows.points.mean(), rows.points_cf_load.mean())

    def test_credits_and_prerequisites(self):
        generator = TranscriptGenerator(self.plan, self.fit, config=self.config)
        result = generator.simulate(400, seed=6)
        plan = pd.read_csv(self.plan).set_index("code")
        tr = result.transcripts.assign(credits=result.transcripts.course.map(plan.credits))
        self.assertLessEqual(tr.groupby(["student", "term"]).credits.sum().max(), self.config.max_credits)
        first_pass = tr[tr.grade_index >= 1].groupby(["student", "course"]).term.min().unstack()
        dependent = tr[tr.course == "DATA201"]
        self.assertGreater(len(dependent), 0)
        for requirement in ("COMP101", "MATH101"):
            self.assertTrue(dependent.term.gt(dependent.student.map(first_pass[requirement])).all())
        n_completed = result.students.completion_term.ge(1).sum()
        self.assertEqual(n_completed, len(first_pass.dropna()))
        last_terms = tr.groupby("student").term.max()
        completed = result.students[result.students.completion_term >= 1]
        self.assertTrue(completed.completion_term.eq(completed.student.map(last_terms)).all())

    def test_no_registrations_produce_empty_truth_and_missing_metrics(self):
        config = Config(n_terms=1, max_credits=9, p_irregular=1, defer_base=1000)
        generator = TranscriptGenerator(self.plan, self.fit, config=config).recenter(n_students=5)
        result = generator.simulate(5, seed=17)
        self.assertEqual(len(result.students), 5)
        self.assertTrue(result.transcripts.empty and result.pair_truth.empty)
        comparison = generator.compare_distributions(result, EXAMPLES / "heldout_counts.csv")
        self.assertTrue(comparison.n_simulated.eq(0).all())
        self.assertTrue(comparison.wasserstein_points.isna().all())

    def test_reject_invalid_inputs(self):
        only_a = Calibration((-1.5, -0.5, 0.5, 1.5), {"A": CourseParameters(0, 1)}, SCALE)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "plan.csv"
            for plan, error in (
                ("A,1,1,B\n", "Undefined prerequisite"),
                ("A,1,1,B\nB,1,1,A\n", "prerequisite cycle"),
                ("A,1,25,\n", "credit cap"),
                ("A,1,1,\nA,2,1,\n", "unique course code"),
            ):
                with self.subTest(plan=plan):
                    path.write_text("code,level,credits,prereqs\n" + plan, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, error):
                        TranscriptGenerator(path, only_a)
            path.write_text("code,F,D,C,B,A\nA,1,1,-1,1,1\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "nonnegative integers"):
                calibrate(path, scale=SCALE)
        with self.assertRaisesRegex(ValueError, "Duplicate pair effect"):
            TranscriptGenerator(self.plan, self.fit, pair_effects=[PairEffect("COMP101", "MATH101", -1),
                                                                  PairEffect("MATH101", "COMP101", 1)])

    def test_user_defined_domains_and_correlation(self):
        with TemporaryDirectory() as directory:
            plan = Path(directory) / "plan.csv"
            frame = pd.read_csv(self.plan).fillna("")
            frame["domain"] = ["core", "quant", "", "quant", "applied", "core"]
            frame.to_csv(plan, index=False)
            with self.assertRaisesRegex(ValueError, "Unknown domains"):
                TranscriptGenerator(plan, self.fit, config=self.config)
            matrix = ((1, 0.2, 0.5), (0.2, 1, 0.0), (0.5, 0.0, 1))
            config = replace(self.config, domains=("core", "quant", "applied"), correlation=matrix)
            result = TranscriptGenerator(plan, self.fit, config=config).simulate(300, seed=4)
            self.assertGreater(len(result.transcripts), 0)
        np.testing.assert_allclose(Config(domains=("a", "b", "c"), rho=0.3).ability_covariance(),
                                   [[1, .3, .3], [.3, 1, .3], [.3, .3, 1]])
        for bad in ({"domains": ("general",)}, {"domains": ("a", "a")},
                    {"domains": ("a", "b"), "correlation": ((1, 2), (2, 1))},
                    {"domains": ("a", "b"), "correlation": ((1, 0.5), (0.4, 1))},
                    {"course_order": "alphabetical"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                Config(**bad)

    def test_random_course_order_respects_rules_and_varies_schedules(self):
        config = replace(self.config, max_credits=6, course_order="random")
        generator = TranscriptGenerator(self.plan, self.fit, config=config)
        result = generator.simulate(1000, seed=9)
        pd.testing.assert_frame_equal(result.transcripts, generator.simulate(1000, seed=9).transcripts)
        plan = pd.read_csv(self.plan).set_index("code")
        tr = result.transcripts.assign(credits=result.transcripts.course.map(plan.credits))
        self.assertLessEqual(tr.groupby(["student", "term"]).credits.sum().max(), 6)
        first = tr[tr.term == 1].groupby("student").course.apply(frozenset)
        self.assertGreater(first.nunique(), 2)
        plan_order = TranscriptGenerator(self.plan, self.fit, config=replace(config, course_order="plan"))
        def together(rows):
            term_one = rows[rows.term == 1].groupby("student").course.apply(set)
            return term_one.map(lambda c: {"COMP101", "MATH101"} <= c).mean()
        fixed = plan_order.simulate(1000, seed=9).transcripts
        self.assertLess(together(result.transcripts), together(fixed) - 0.2)

    def test_mean_domain_ability_requires_positive_variance(self):
        cases = ({"domains": ("technical", "managerial", "applied"), "rho": -0.5},
                 {"correlation": ((1, -1), (-1, 1))})
        for options in cases:
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, "mean domain ability"):
                Config(**options)
        valid = replace(self.config, correlation=((1, 1), (1, 1)))
        result = TranscriptGenerator(self.plan, self.fit, config=valid).simulate(100, seed=5)
        self.assertTrue(np.isfinite(result.students.admission).all())





    def test_replication_script_scores_estimators_and_leakage(self):
        import sys
        sys.path.insert(0, str(EXAMPLES))
        try:
            from replications import leakage, run, summarise
        finally:
            sys.path.remove(str(EXAMPLES))
        draws = run(reps=2, students=400)
        summary = summarise(draws)
        self.assertEqual(len(summary), 24)
        self.assertTrue(summary.target[summary.pair == "DES101-MATH101"].eq(0).all())
        self.assertTrue((summary.estimable + summary.unestimable).eq(2).all())
        self.assertTrue(summary.coverage.dropna().between(0, 1).all())
        leak = leakage(draws)
        self.assertEqual(len(leak), 12)
        self.assertTrue({"direct_contribution", "total_contribution"} <= set(leak.columns))


    def test_temporal_validation_runs_on_synthetic_inputs(self):
        import runpy, sys
        from tempfile import TemporaryDirectory
        script = Path(__file__).resolve().parents[1] / "validation" / "temporal" / "temporal_validation.py"
        plan = pd.read_csv(script.parent / "cis_plan.csv")
        codes = list(plan.code[:6])
        grades = ["F", "D", "Dp", "C", "Cp", "B", "Bp", "A", "Ap"]
        rng = np.random.default_rng(5)
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            calib = pd.DataFrame(rng.integers(3, 20, size=(len(codes), len(grades))), columns=grades)
            calib.insert(0, "code", codes)
            calib.to_csv(tmp / "calib.csv", index=False)
            rows = []
            for code in codes[:3]:
                for term, mode in (("2019 Fall", "in_person"), ("2020 Fall", "remote")):
                    counts = dict(zip(grades, rng.integers(1, 6, size=len(grades)).tolist()))
                    rows.append({"code": code, "course": code, "report_code": code, "term": term, "mode": mode,
                                 "report_files": "synthetic", "match_basis": "synthetic", **counts,
                                 "n_graded": sum(counts.values())})
            pd.DataFrame(rows).to_csv(tmp / "hold.csv", index=False)
            argv, sys.argv = sys.argv, [str(script), "--calibration", str(tmp / "calib.csv"),
                                        "--holdout", str(tmp / "hold.csv"), "--output", str(tmp / "out")]
            try:
                runpy.run_path(str(script), run_name="__main__")
            finally:
                sys.argv = argv
            summary = pd.read_csv(tmp / "out" / "temporal_summary.csv")
            self.assertEqual(set(summary["mode"]), {"in_person", "remote"})
            self.assertEqual(len(summary), 6)

    def test_temporal_validation_runs_on_local_inputs(self):
        import runpy, sys
        from tempfile import TemporaryDirectory
        script = Path(__file__).resolve().parents[1] / "validation" / "temporal" / "temporal_validation.py"
        if not (script.parent / "calibration_2025_2026.csv").exists():
            self.skipTest("Al-Baha count files missing")
        with TemporaryDirectory() as out:
            argv, sys.argv = sys.argv, [str(script), "--output", out]
            try:
                runpy.run_path(str(script), run_name="__main__")
            finally:
                sys.argv = argv
            summary = pd.read_csv(Path(out) / "temporal_summary.csv")
            self.assertEqual(len(summary), 6)
            self.assertTrue(set(summary["mode"]) == {"in_person", "remote"})


if __name__ == "__main__":
    unittest.main()
