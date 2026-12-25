"""Reproduce the Computer Science grade-distribution comparison for the JEDM draft."""

import argparse
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

from transcript_sim import Config, GradeScale, TranscriptGenerator, calibrate


SCALE = GradeScale()
GRADES = list(SCALE.labels)
ARABIC_GRADES = dict(zip(("هـ", "د", "د+", "ج", "ج+", "ب", "ب+", "أ", "أ+"), GRADES, strict=True))
SPLITS = ("development", "holdout")
MINIMUM_COUNTS = (10, 5)
SEED = 143310
DEVELOPMENT_STUDENTS = 35
DEFAULT_COUNTS = Path(__file__).with_name("cs_143310_split_counts.csv")
DEFAULT_PLAN = Path(__file__).with_name("cs_143310_core_plan.csv")


def read_csv(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def prepare_counts(records_path, crosswalk_path):
    """Create paired course margins using the documented student split and plan subset."""
    prefix, number = "رمز المقرر", "رقم المقرر"
    student, term, letter = "الرقم الجامعي", "الفصل الدراسي", "الدرجة الحرفية"
    records = read_csv(records_path)[[student, term, prefix, number, letter]].apply(lambda col: col.str.strip())
    if (records[[student, term, prefix, number]] == "").any().any():
        raise ValueError("Student, term and course code are required on every source row")
    if not (records[prefix].str.fullmatch(r"\d{4}") & records[number].str.fullmatch(r"\d{4}")).all():
        raise ValueError("Course code and course number must each have four digits")
    records["code"] = records[prefix] + records[number]
    if records.duplicated([student, term, "code"]).any():
        raise ValueError("Duplicate student, term and course keys require resolution before aggregation")
    if not records[letter].isin([*ARABIC_GRADES, "ند", "0", ""]).all():
        raise ValueError("The grade extract contains an unexpected letter code")

    crosswalk = read_csv(crosswalk_path)
    core = crosswalk.loc[crosswalk["included_in_structural_test"].eq("1"), "code_143310"]
    records = records.loc[records["code"].isin(core) & records[letter].isin(ARABIC_GRADES)].copy()
    students = np.random.default_rng(SEED).permutation(sorted(records[student].unique()))
    if len(students) <= DEVELOPMENT_STUDENTS:
        raise ValueError("The extract needs students in both the development and holdout groups")
    records["split"] = np.where(records[student].isin(students[:DEVELOPMENT_STUDENTS]), *SPLITS)
    records["grade"] = records[letter].map(ARABIC_GRADES)

    counts = (records.groupby(["split", "code", "grade"]).size().unstack(fill_value=0)
              .reindex(columns=GRADES, fill_value=0))
    totals = counts.sum(axis=1).unstack("split", fill_value=0)
    eligible = totals.index[totals[SPLITS[0]].ge(MINIMUM_COUNTS[0]) & totals[SPLITS[1]].ge(MINIMUM_COUNTS[1])]
    return counts.loc[counts.index.get_level_values("code").isin(eligible)].reset_index()


def grade_probabilities(counts):
    return counts / counts.sum(axis=1, keepdims=True)


def score(prediction, observed, points):
    difference = prediction - observed
    mean_error = np.abs(difference @ points).mean()
    distribution_distance = np.abs(difference.cumsum(axis=1)[:, :-1]) @ np.diff(points)
    return mean_error, np.median(distribution_distance)


def compare(counts):
    """Compare fitted ordinal probabilities and empirical development frequencies."""
    if set(counts.split) != set(SPLITS):
        raise ValueError("Counts must contain development and holdout groups")
    if counts.duplicated(["split", "code"]).any():
        raise ValueError("Each split and course must appear once in the count table")
    margins = counts.set_index(["split", "code"])[GRADES].apply(pd.to_numeric)
    values = margins.to_numpy()
    if not np.isfinite(values).all() or (values < 0).any() or not np.equal(values, np.floor(values)).all():
        raise ValueError("Grade counts must be finite nonnegative integers")
    development, holdout = (margins.loc[split].sort_index() for split in SPLITS)
    if not development.index.equals(holdout.index) or development.empty:
        raise ValueError("Development and holdout must contain the same nonempty course set")
    for split, table, minimum in zip(SPLITS, (development, holdout), MINIMUM_COUNTS, strict=True):
        if table.sum(axis=1).lt(minimum).any():
            raise ValueError(f"Every {split} course must have at least {minimum} recorded grades")

    fit = calibrate(StringIO(development.to_csv()), scale=SCALE)
    locations = np.array([fit.courses[code].mu for code in development.index])
    spreads = np.array([fit.courses[code].sigma for code in development.index])
    thresholds = np.array(fit.thresholds)
    cumulative = ndtr((thresholds - locations[:, None]) / spreads[:, None])
    model = np.diff(cumulative, axis=1, prepend=0, append=1)
    empirical = grade_probabilities(development.to_numpy(dtype=float))
    observed = grade_probabilities(holdout.to_numpy(dtype=float))
    points = np.array(SCALE.points)
    scores = [score(p, observed, points) for p in (model, empirical)]
    summary = pd.DataFrame({
        "method": ["Ordinal grade model", "Development grade frequencies"],
        "courses": len(development),
        "development_grades": int(development.to_numpy().sum()),
        "holdout_grades": int(holdout.to_numpy().sum()),
        "mean_absolute_course_mean_gap": [value[0] for value in scores],
        "median_wasserstein_points": [value[1] for value in scores],
    })
    return summary, fit


def verify_registration(plan_path, calibration):
    """Check the course graph and credit cap on the documented part of the plan."""
    plan = read_csv(plan_path)
    if plan["code"].duplicated().any():
        raise ValueError("Course codes must be unique in the plan")
    plan = plan.set_index("code")
    for order in ("plan", "random"):
        config = Config(n_terms=12, max_credits=20, course_order=order)
        generator = TranscriptGenerator(plan_path, calibration, config=config)
        result = generator.simulate(200, seed=SEED)
        attempts = result.transcripts.assign(
            credits=result.transcripts.course.map(plan.credits.astype(int)),
            level=result.transcripts.course.map(plan.level.astype(int)),
        )
        if set(attempts.course) != set(plan.index) or attempts.term.lt(attempts.level).any():
            raise AssertionError(f"Course coverage or level check failed for {order} registration order")
        if attempts.groupby(["student", "term"]).credits.sum().gt(config.max_credits).any():
            raise AssertionError(f"Credit cap exceeded for {order} registration order")

        passing_index = calibration.scale.labels.index(calibration.scale.pass_label)
        first_pass = attempts.loc[attempts.grade_index.ge(passing_index)].groupby(["student", "course"]).term.min()
        for code, row in plan.iterrows():
            registered = attempts.loc[attempts.course.eq(code), ["student", "term"]]
            for prerequisite in filter(None, row.prereqs.split(";")):
                keys = pd.MultiIndex.from_arrays([registered.student, [prerequisite] * len(registered)])
                passes = first_pass.reindex(keys).to_numpy()
                if not (passes < registered.term.to_numpy()).all():
                    raise AssertionError(f"Prerequisite {prerequisite} was unmet for course {code}")
        print(f"{order}: checked {len(attempts):,} attempts across {len(plan)} courses")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", type=Path, default=DEFAULT_COUNTS, help="Aggregate comparison input CSV")
    parser.add_argument("--student-records", type=Path, help="Original grade extract for local regeneration")
    parser.add_argument("--plan-crosswalk", type=Path, help="Plan crosswalk used to select eligible courses")
    parser.add_argument("--check-registration", action="store_true", help="Also run checks on the documented plan")
    parser.add_argument("--core-plan", type=Path, default=DEFAULT_PLAN, help="Course plan for the registration checks")
    args = parser.parse_args()
    if bool(args.student_records) != bool(args.plan_crosswalk):
        parser.error("Use --student-records and --plan-crosswalk together")
    if args.student_records:
        counts = prepare_counts(args.student_records, args.plan_crosswalk)
    else:
        if not args.counts.exists():
            parser.error(f"{args.counts} not found.")
        counts = read_csv(args.counts)
    summary, calibration = compare(counts)
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    if args.check_registration:
        verify_registration(args.core_plan, calibration)


if __name__ == "__main__":
    main()
