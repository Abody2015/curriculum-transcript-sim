"""Repeat the six-course example and score three co-enrolment estimators against the planted truth.

Usage: python examples/replications.py [--reps 500] [--students 2500] [--out draws.csv]

Four registration scenarios share the fictional inputs. They cross the course-ordering rule with
the term credit cap. Under "plan" order, eligible courses are registered in plan order; under
"random" order, they are shuffled within each level. With a 9-credit cap, plan order puts the
three first-level courses together for regular students, so separate enrolment arises from
deferral or repetition. A 6-credit cap forces a choice among the three first-level courses.

Each replication draws a cohort and estimates the average direct effect on co-enrolled attempts of
COMP101 with MATH101 (planted shift -0.65) and of DES101 with MATH101 (null). The estimators use
observable fields only:

* unadjusted: course-specific mean differences between concurrent and separate attempts, averaged
  over the two courses;
* adjusted: the same contrast from a linear model that adds the admission score, a repeat-attempt
  indicator and the term load;
* co-enrolment: admission and repeat attempts plus course-specific indicators for co-enrolment
  with every other course. Term load is omitted because it equals one plus those indicators.

Intervals use student-clustered (CR1) standard errors and a normal 95% critical value. The target
in each replication is the mean of ``effect_points`` in ``pair_truth``. A fit is unestimable when
the design cannot separate the two co-enrolment coefficients; such fits are counted, not scored.

Two contrasts measure how much of the null-pair error the planted adverse shift contributes.
The direct contrast re-estimates the null pair on the same attempts after replacing the grades
of co-enrolled adverse-pair attempts with their ``points_cf_pair`` values; schedules and all other
draws are unchanged. The total contrast redraws each replication with the adverse shift set to
zero and the same seed; it also absorbs changes in recentred offsets, progression and schedules. Centred coverage subtracts the mean error before checking intervals,
which shows whether the standard errors match the spread of the estimates.
"""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from transcript_sim import Config, GradeScale, PairEffect, TranscriptGenerator, calibrate

HERE = Path(__file__).resolve().parent
ADVERSE, NULL = ("COMP101", "MATH101"), ("DES101", "MATH101")
BASE = Config(n_terms=6, max_credits=9, p_irregular=0.35, gamma=-0.08, load_ref=3,
              drop_terms=2, drop_base=-3.4)
SCENARIOS = {"plan_cap9": BASE, "random_cap9": replace(BASE, course_order="random"),
             "plan_cap6": replace(BASE, max_credits=6), "random_cap6": replace(BASE, max_credits=6, course_order="random")}
ESTIMATORS = ("unadjusted", "adjusted", "coenrolment")
Z95 = 1.959964


def clustered_contrast(y, x, clusters, weights, contrast_columns):
    """Return the weighted coefficient contrast and its CR1 standard error, or NaNs if unestimable."""

    reduced = np.delete(x, contrast_columns, axis=1)
    if np.linalg.matrix_rank(x) - np.linalg.matrix_rank(reduced) < len(contrast_columns):
        return np.nan, np.nan
    xtx_inv = np.linalg.pinv(x.T @ x)
    beta = xtx_inv @ x.T @ y
    scores = x * (y - x @ beta)[:, None]
    _, groups = np.unique(clusters, return_inverse=True)
    summed = np.zeros((groups.max() + 1, x.shape[1]))
    np.add.at(summed, groups, scores)
    g, n, k = len(summed), len(y), x.shape[1]
    cov = xtx_inv @ (summed.T @ summed) @ xtx_inv * g / (g - 1) * (n - 1) / (n - k)
    return float(weights @ beta), float(np.sqrt(weights @ cov @ weights))


def estimate(result, pair):
    a, b = sorted(pair)
    tr = result.transcripts.sort_values(["student", "term"], kind="stable")
    tr = tr.assign(repeat=tr.groupby(["student", "course"]).cumcount().gt(0).astype(float))
    rows = tr[tr.course.isin((a, b))].copy()
    rows["together"] = rows.groupby(["student", "term"]).course.transform("size").eq(2).astype(float)
    rows["admission"] = rows.student.map(result.students.set_index("student").admission)
    is_a = rows.course.eq(a).to_numpy(float)
    together = rows.together.to_numpy()
    schedule = tr.assign(flag=1).pivot_table(index=["student", "term"], columns="course", values="flag",
                                             aggfunc="max", fill_value=0)
    others = [c for c in schedule.columns if c not in (a, b)]
    with_other = schedule.loc[pd.MultiIndex.from_frame(rows[["student", "term"]]), others].to_numpy(float)
    with_other = np.column_stack([with_other * is_a[:, None], with_other * (1 - is_a)[:, None]])
    with_other = with_other[:, with_other.std(axis=0) > 0]
    with_other = with_other - with_other.mean(axis=0)
    design = np.column_stack([is_a, 1 - is_a, together * is_a, together * (1 - is_a)])
    covariates = rows[["admission", "repeat", "load"]].to_numpy(float)
    covariates = covariates - covariates.mean(axis=0)
    y, ids = rows.points.to_numpy(float), rows.student.to_numpy()
    truth = result.pair_truth
    target = truth[(truth.course_a == a) & (truth.course_b == b)].effect_points.mean()
    out = {"pair": f"{a}-{b}", "target": target, "exposed_terms": int(together.sum() / 2),
           "separate_attempts": int((together == 0).sum())}
    models = {"unadjusted": design,
              "adjusted": np.column_stack([design, covariates]),
              "coenrolment": np.column_stack([design, covariates[:, :2], with_other])}
    for name, x in models.items():
        weights = np.r_[0, 0, 0.5, 0.5, np.zeros(x.shape[1] - 4)]
        out[f"{name}_estimate"], out[f"{name}_se"] = clustered_contrast(y, x, ids, weights, [2, 3])
    return out


def remove_pair_shift(result, pair):
    """Return the draw with co-enrolled attempts of ``pair`` set to their pair counterfactual grades."""

    a, b = sorted(pair)
    truth = result.pair_truth
    truth = truth[(truth.course_a == a) & (truth.course_b == b)]
    cf = truth.set_index(["student", "term", "course"]).points_cf_pair
    tr = result.transcripts.copy()
    key = pd.MultiIndex.from_frame(tr[["student", "term", "course"]])
    hit = key.isin(cf.index)
    tr.loc[hit, "points"] = cf.reindex(key[hit]).to_numpy()
    return replace(result, transcripts=tr)


def generators(fit, config, adverse_shift):
    pairs = [PairEffect(*ADVERSE, adverse_shift), PairEffect(*NULL, 0.0)]
    return TranscriptGenerator(HERE / "courses.csv", fit, config=config,
                               pair_effects=pairs).recenter(n_students=6000, seed=71)


def run(reps, students, seed=2026, paired=True):
    scale = GradeScale(("F", "D", "C", "B", "A"), (0, 1, 2, 3, 4), "D")
    fit = calibrate(HERE / "grade_counts.csv", scale=scale)
    seeds = np.random.SeedSequence(seed).generate_state(reps)
    rows = []
    for scenario, config in SCENARIOS.items():
        planted = generators(fit, config, -0.65)
        removed = generators(fit, config, 0.0) if paired else None
        for rep, draw_seed in enumerate(seeds):
            result = planted.simulate(students, seed=int(draw_seed))
            for pair in (ADVERSE, NULL):
                rows.append({"scenario": scenario, "rep": rep, "adverse_shift": -0.65, "draw": "planted",
                             **estimate(result, pair)})
            rows.append({"scenario": scenario, "rep": rep, "adverse_shift": 0.0, "draw": "direct",
                         **estimate(remove_pair_shift(result, ADVERSE), NULL)})
            if paired:
                rows.append({"scenario": scenario, "rep": rep, "adverse_shift": 0.0, "draw": "redrawn",
                             **estimate(removed.simulate(students, seed=int(draw_seed)), NULL)})
    return pd.DataFrame(rows)


def summarise(draws):
    """Bias, spread, RMSE, mean SE, coverage and centred coverage for each scenario, pair and estimator."""

    scored = draws[draws["draw"].eq("planted")]
    parts = []
    for name in ESTIMATORS:
        err = scored[f"{name}_estimate"] - scored.target
        parts.append(scored.assign(estimator=name, error=err, se=scored[f"{name}_se"]))
    long = pd.concat(parts)
    rows = []
    for (scenario, pair, estimator), g in long.groupby(["scenario", "pair", "estimator"], sort=False):
        ok = g.dropna(subset=["error", "se"])
        bias = ok.error.mean()
        rows.append({"scenario": scenario, "pair": pair, "estimator": estimator,
                     "target": g.target.mean(), "estimable": len(ok), "unestimable": len(g) - len(ok),
                     "bias": bias, "empirical_sd": ok.error.std(), "rmse": float(np.sqrt((ok.error ** 2).mean())),
                     "mean_se": ok.se.mean(), "coverage": (ok.error.abs() <= Z95 * ok.se).mean(),
                     "centred_coverage": ((ok.error - bias).abs() <= Z95 * ok.se).mean()})
    return pd.DataFrame(rows)


def leakage(draws):
    """Mean paired change in the null-pair estimate caused by the planted adverse shift.

    ``direct`` holds schedules and draws fixed; ``total`` redraws the cohort without the shift.
    """

    null = draws[draws.pair.eq("-".join(sorted(NULL)))]
    wide = null.pivot_table(index=["scenario", "rep"], columns="draw",
                            values=[f"{e}_estimate" for e in ESTIMATORS])
    rows = []
    for scenario, g in wide.groupby(level="scenario", sort=False):
        for name in ESTIMATORS:
            row = {"scenario": scenario, "estimator": name}
            for label, other in (("direct", "direct"), ("total", "redrawn")):
                if (f"{name}_estimate", other) not in g:
                    continue
                diff = (g[(f"{name}_estimate", "planted")] - g[(f"{name}_estimate", other)]).dropna()
                row.update({f"{label}_pairs": len(diff), f"{label}_contribution": diff.mean(),
                            f"{label}_se": diff.std() / np.sqrt(len(diff))})
            rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reps", type=int, default=500)
    parser.add_argument("--students", type=int, default=2500)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    draws = run(args.reps, args.students)
    if args.out:
        draws.to_csv(args.out, index=False)
    pd.set_option("display.width", 220)
    print(summarise(draws).round(3).to_string(index=False))
    print()
    print(leakage(draws).round(3).to_string(index=False))
