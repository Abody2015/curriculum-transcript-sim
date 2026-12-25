# Changelog

## 0.2.3

- Add `validation/temporal/`, which fits the grade model to 17 Computer Information Systems course reports from 2025/26 and scores the simulated grade distributions against 20 course-terms from autumn 2018 to spring 2021, labelled by assessment mode (in person or remote).
- The main summary keeps course-terms with at least 30 course-specific calibration grades and 10 holdout grades, and reports absolute and signed gaps in course means and Wasserstein distances for the simulation, the fitted ordinal probabilities and the empirical 2025/26 frequencies.
- The temporal comparison now reports the gap expected from sampling alone for each course-term.
- Add `validation/external/external_validation.py`, which checks the grade calibration on two public data sets: student results from the Information Systems programme at the Federal University of Uberlândia, 2009-2019 (doi:10.17632/vggp27d2t5.2, CC BY 4.0), and letter-grade counts for computer science courses at the University of Illinois Urbana-Champaign, 2014-2026, released under FOIA requests (github.com/wadefagen/datasets). The raw files are read from local paths and are not redistributed; summary results ship in `validation/external/results/`.
- Al-Baha University count files (2025/26 calibration, 2018-2021 course reports, Computer Science split counts) ship as aggregate counts with no student identifiers; the 2025/26 counts match the archived replication package. The temporal script also accepts other input paths, and the course crosswalk records the counts used.
- `examples/replications.py` now crosses course order (plan, random) with the credit cap (9, 6), so the ordering contrast is no longer confounded with the cap. It adds a direct leakage contrast that resets adverse-pair grades to `points_cf_pair` on the same attempts, beside the total contrast from a redraw. Earlier "fixed" and "random" results correspond to `plan_cap9` and `random_cap6`.
- The temporal script reports a sensitivity run without the spring 2021 Systems Analysis and Design report, whose grade bands (219) and completing count (222) disagree; the crosswalk records the counts used.
- The external script records the SHA-256 of the Illinois file used and warns when another version is supplied.
- The FACOM sensitivity run that adds failures for absence (at their recorded marks) now keeps the student split of the main run and its students, so only the added attempts differ.
- A synthetic-input test exercises the temporal script without the restricted counts.
- Simulation code is unchanged from 0.2.1.

## 0.2.2

- Restore `examples/replications.py`, which version 0.2.1 described but omitted. The script scores three estimators over 500 replications per registration scenario, reports unestimable fits separately, and gives coverage both as observed and after centring the estimation errors.
- Add a paired run with the adverse shift removed under the same seeds. The mean paired change in the null-pair estimate measures the error contributed by the planted shift.
- Ship the summary tables as `examples/replication_summary.csv` and `examples/replication_leakage.csv`.
- Check duplicate keys in the Computer Science validation script directly instead of through the `verify_integrity` argument, which pandas has deprecated.
- Simulation code is unchanged from 0.2.1, so outputs for a given seed are identical.

## 0.2.1

- Add GitHub citation and Zenodo deposit metadata, and include the synthetic benchmark summary.
- Validate the variance of the mean domain ability before standardising it. Correlation structures with a constant mean domain ability raise an input error.
- Report unestimable benchmark fits separately. Show the contribution from the planted shift and coverage after centring the estimation errors.

## 0.2.0

- `Config.domains` declares any number of named ability domains. `Config.correlation` accepts a full correlation matrix; without it, domains are equicorrelated with `rho`. Plans may use these names or `general`.
- `Config.course_order="random"` orders eligible courses at random within each level before the credit cap is applied. The default `"plan"` keeps CSV order.
- `examples/replications.py` repeats the six-course benchmark under two registration scenarios and reports bias, RMSE, mean standard error and 95% interval coverage for three estimators.
- Tests cover the new options and the replication script. A GitHub Actions workflow runs the suite on Python 3.10 to 3.13.
- With default settings, output for a given seed is identical to version 0.1.0.

## 0.1.0

- First packaged release adapted from the archived study code.
