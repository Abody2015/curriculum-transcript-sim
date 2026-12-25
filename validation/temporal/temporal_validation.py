"""Temporal transfer of a 2025/26 grade calibration to CIS course reports from 2018 to 2021.

Usage: python validation/temporal/temporal_validation.py --calibration FILE --holdout FILE [--output DIR]

The Al-Baha University inputs are aggregate grade counts by course with no student identifiers. The
2025/26 counts match those in the archived replication package (Adrees, 2026). course_crosswalk.csv
documents the matched course-terms and the counts used.

The ordinal model is fitted only to the 2025/26 calibration counts (17 Computer Information Systems
courses, in-person assessment). The archived 46-course plan is recentred and four cohorts of 5,000
students are simulated with zero pair and load shifts. Each course-term in
holdout_course_reports_2018_2021.csv is then scored against three predictions: the simulated
attempts, the fitted ordinal probabilities and the course's empirical 2025/26 frequencies.

Holdout terms are labelled by assessment mode. Autumn 2018, spring 2019 and autumn 2019 were
assessed in person. From spring 2020 to spring 2021 final examinations were reduced to 20% and taken
online through the university's learning management system. The main summary keeps course-terms with
at least 30 course-specific calibration grades and 10 holdout grades. Each gap is set beside the gap that
sampling alone would produce, from 2,000 draws of the holdout size from the 2025/26 frequencies.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import wasserstein_distance

from transcript_sim import Config, GradeScale, TranscriptGenerator, calibrate

HERE = Path(__file__).resolve().parent
SCALE = GradeScale()
GRADES = list(SCALE.labels)
POINTS = np.array(SCALE.points)
SEEDS = (241211, 241212, 241213, 241214)
MIN_CALIBRATION, MIN_HOLDOUT = 30, 10
# Sensitivity exclusion: the spring 2021 Systems Analysis and Design report lists 219 graded students in
# its grade bands but 222 completing students across its sections; the main analysis uses the 219.
SENSITIVITY_EXCLUDE = (("IS1257", "2021 Spring"),)


def simulated_counts(generator, codes):
    total = pd.DataFrame(0, index=codes, columns=GRADES, dtype="int64")
    for seed in SEEDS:
        tr = generator.simulate(5000, seed=seed).transcripts
        tr = tr[tr.course.isin(codes)]
        total += (tr.groupby(["course", "grade"]).size().unstack(fill_value=0)
                  .reindex(index=codes, columns=GRADES, fill_value=0))
    return total


def main(output, calib_path, holdout_path):
    for path in (calib_path, holdout_path):
        if not Path(path).exists():
            raise SystemExit(f"{path} not found.")
    calib = pd.read_csv(calib_path, dtype={"code": str})
    if calib.code.duplicated().any():
        raise ValueError("Calibration codes must be unique")
    calib = calib.set_index("code")
    fitted = calibrate(calib_path, scale=SCALE)
    generator = TranscriptGenerator(HERE / "cis_plan.csv", fitted, config=Config()).recenter(8000, passes=3, seed=241210)
    hold = pd.read_csv(holdout_path, dtype={"code": str, "report_code": str})
    codes = sorted(hold.code.unique())
    sim = simulated_counts(generator, codes)

    rng = np.random.default_rng(241215)
    rows = []
    for _, h in hold.iterrows():
        obs_counts = h[GRADES].to_numpy(float)
        obs = obs_counts / obs_counts.sum()
        p = fitted.courses[h.code]
        ordinal = np.diff(ndtr((np.array(fitted.thresholds) - p.mu) / p.sigma), prepend=0, append=1)
        cal = calib.loc[h.code, GRADES].to_numpy(float)
        empirical = cal / cal.sum()
        noise = np.abs((rng.multinomial(int(obs_counts.sum()), empirical, size=2000) / obs_counts.sum() - empirical) @ POINTS)
        preds = {"transcript_simulation": sim.loc[h.code].to_numpy(float) / sim.loc[h.code].sum(),
                 "ordinal_grade_model": ordinal, "empirical_2025_26": empirical}
        for method, q in preds.items():
            gap = float((obs - q) @ POINTS)
            rows.append({"code": h.code, "course": h.course, "term": h.term, "mode": h["mode"],
                         "match_basis": h.match_basis, "method": method, "n_holdout": int(obs_counts.sum()),
                         "n_calibration": int(cal.sum()), "observed_mean": float(obs @ POINTS),
                         "predicted_mean": float(q @ POINTS), "signed_gap": gap, "abs_gap": abs(gap),
                         "wasserstein": wasserstein_distance(POINTS, POINTS, obs, q),
                         "observed_share_A_or_Ap": float(obs[-2:].sum()), "predicted_share_A_or_Ap": float(q[-2:].sum()),
                         "sampling_abs_gap": float(noise.mean()), "gap_exceeds_sampling_95": bool(abs(gap) > np.quantile(noise, 0.95))})
    m = pd.DataFrame(rows)
    m["main"] = (m.n_calibration >= MIN_CALIBRATION) & (m.n_holdout >= MIN_HOLDOUT)
    summary = (m[m.main].groupby(["method", "mode"])
               .agg(course_terms=("code", "size"), courses=("code", "nunique"), grades=("n_holdout", "sum"),
                    mean_abs_gap=("abs_gap", "mean"), mean_signed_gap=("signed_gap", "mean"),
                    median_wasserstein=("wasserstein", "median"),
                    sampling_abs_gap=("sampling_abs_gap", "mean"), share_beyond_sampling=("gap_exceeds_sampling_95", "mean"))
               .reset_index())
    excluded = pd.Series(False, index=m.index)
    for code, term in SENSITIVITY_EXCLUDE:
        excluded |= m.code.eq(code) & m.term.eq(term)
    sensitivity = (m[m.main & ~excluded].groupby(["method", "mode"])
                   .agg(course_terms=("code", "size"), grades=("n_holdout", "sum"),
                        mean_abs_gap=("abs_gap", "mean"), mean_signed_gap=("signed_gap", "mean"))
                   .reset_index().assign(excluded="; ".join(f"{c} {t}" for c, t in SENSITIVITY_EXCLUDE)))
    sim_main = m[m.main & m.method.eq("transcript_simulation")]
    both = sim_main.groupby("code")["mode"].nunique().pipe(lambda s: s[s == 2].index)
    paired = (sim_main[sim_main.code.isin(both)].groupby(["code", "course", "mode"]).signed_gap.mean()
              .unstack("mode").assign(remote_minus_in_person=lambda d: d.remote - d.in_person).reset_index())
    output.mkdir(parents=True, exist_ok=True)
    m.to_csv(output / "temporal_course_term_metrics.csv", index=False, float_format="%.6f")
    summary.to_csv(output / "temporal_summary.csv", index=False, float_format="%.6f")
    sensitivity.to_csv(output / "temporal_summary_sensitivity.csv", index=False, float_format="%.6f")
    paired.to_csv(output / "temporal_paired_courses.csv", index=False, float_format="%.6f")
    sim.to_csv(output / "temporal_simulated_counts.csv")
    meta = {"calibration_courses": len(calib), "calibration_grades": int(calib[GRADES].to_numpy().sum()),
            "holdout_course_terms": len(hold), "holdout_grades": int(hold.n_graded.sum()),
            "main_course_terms": int(sim_main.shape[0]), "main_grades": int(sim_main.n_holdout.sum()),
            "min_calibration": MIN_CALIBRATION, "min_holdout": MIN_HOLDOUT, "seeds": SEEDS}
    (output / "temporal_run_details.json").write_text(json.dumps(meta, indent=2) + "\n")
    pd.set_option("display.width", 200)
    print(summary.round(3).to_string(index=False)); print(sensitivity.round(3).to_string(index=False)); print(paired.round(3).to_string(index=False))
    print(sim_main[["code", "term", "mode", "n_holdout", "observed_mean", "predicted_mean", "signed_gap", "wasserstein"]].round(3).to_string(index=False))
    print(meta)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--calibration", type=Path, default=HERE / "calibration_2025_2026.csv")
    ap.add_argument("--holdout", type=Path, default=HERE / "holdout_course_reports_2018_2021.csv")
    ap.add_argument("--output", type=Path, default=HERE / "results")
    a = ap.parse_args()
    main(a.output, a.calibration, a.holdout)
