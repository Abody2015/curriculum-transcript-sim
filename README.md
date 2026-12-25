# Curriculum Transcript Sim

This author-review bundle accompanies the generator manuscript.

Curriculum Transcript Sim generates fictional student transcripts from a course plan and course-level grade counts. It supports explicit co-enrolment effects and returns the corresponding grade contrasts for evaluating an advising or statistical method.

## Install and run

From the directory containing `pyproject.toml`, run `python -m pip install .` in a Python 3.10 or newer environment. The package uses NumPy, pandas and SciPy. Open `examples/generate_transcripts.ipynb` from this directory or from `examples/` to work through a fictional six-course programme. Jupyter is needed to open the notebook interactively. The simulator runs independently of Jupyter.

```python
from transcript_sim import Config, GradeScale, PairEffect, TranscriptGenerator, calibrate

scale = GradeScale(("F", "D", "C", "B", "A"), (0, 1, 2, 3, 4), "D")
fit = calibrate("examples/grade_counts.csv", scale=scale)
config = Config(n_terms=6, max_credits=9, p_irregular=0.35, gamma=-0.08,
                load_ref=3, drop_terms=2, drop_base=-3.4)
generator = TranscriptGenerator(
    "examples/courses.csv", fit, config=config,
    pair_effects=[PairEffect("COMP101", "MATH101", -0.65),
                  PairEffect("DES101", "MATH101", 0.0)],
).recenter(n_students=6000, seed=71)
result = generator.simulate(2500, seed=137)
fit_check = generator.compare_distributions(result, "examples/heldout_counts.csv")
```

Run `python -m unittest discover -s tests -v` after installation. `python examples/replications.py --reps 500` repeats the notebook example under four registration scenarios (plan or random course order, crossed with a 9- or 6-credit cap), scores three estimators against the planted target, and measures how much the adverse shift moves the null-pair estimate: directly, on the same attempts with adverse-pair grades reset to `points_cf_pair`, and in total, through a redraw with that shift removed. `python validation/temporal/temporal_validation.py` scores a 2025/26 calibration against Computer Information Systems course reports from autumn 2018 to spring 2021, separately for in-person and remote assessment terms. The Al-Baha University count files ship in `validation/temporal/`; they hold aggregate grade counts by course and no student identifiers, and the 2025/26 counts match the archived replication package. `validation/temporal/course_crosswalk.csv` documents the matched course-terms, and results ship in `validation/temporal/results/`. `python validation/external/external_validation.py --facom DIR --illinois uiuc-gpa-dataset.csv` repeats the calibration checks on public data from the Federal University of Uberlândia (Mendeley Data, doi:10.17632/vggp27d2t5.2) and the University of Illinois (github.com/wadefagen/datasets, `gpa/uiuc-gpa-dataset.csv`, spring/summer 2026 update; the script checks its SHA-256). Download both files first. The 500-replication results ship as `examples/replication_summary.csv` and `examples/replication_leakage.csv`.

For a reproducible simulation, record the input CSVs, grade scale, configuration, shifts, recentering cohort size and seed, simulation seed, package version and dependency versions. Derive independent seeds for repeated simulation runs.

To reproduce the comparison with the original application, run `python tests/verify_archival_v1.py /path/to/advising-simulation` with the unpacked v1 archive from the source record in `NOTICE.md`. The check runs the archived generator, uses course-level inputs, and prints the compatibility and calibration results.

## CSV inputs

| File | Required columns | Rules |
| --- | --- | --- |
| Course plan | `code`, `level`, `credits`, `prereqs` | One row per course. `code` is text. `level` and `credits` are positive integers. `prereqs` is blank or contains prerequisite codes separated by semicolons. Every prerequisite must appear in the plan. Every course counts toward completion. |
| Grade counts | `code`, then one column for each `GradeScale.labels` entry | One row per reported course, with nonnegative integer counts and a positive row total. Fit counts need at least one observation in every grade category across the calibration set. The comparison accepts a separate file with the same layout. |

The plan accepts an optional `domain` column. Its values must be names listed in `Config.domains` or `general`; a blank value or missing column gives `general`. The default domains are `technical` and `managerial`, which reproduce version 0.1.0. Other columns are ignored. Course codes are case-sensitive. Courses without a grade report use the median fitted location and scale. `GradeScale` requires at least three ordered categories with strictly increasing point values and a first passing label. The default uses `F,D,Dp,C,Cp,B,Bp,A,Ap`, with `D` as the first passing grade. Use the observed counts for graded attempts and record how exclusions and withdrawals were treated upstream.

## Model and configuration

Calibration fits a shared-threshold ordinal probit model by maximum likelihood. The fitted mean course location and mean log scale are both zero. Registration sorts the plan by level and keeps CSV order within each level. A student takes the eligible prefix within the credit cap after deferral. Failed attempts remain eligible subject to the plan rules, while passing grades unlock prerequisites from the following term. Programme withdrawal applies at the start of terms 2 through `drop_terms + 1` to students who have yet to finish. Configure the horizon and cap through `n_terms` and `max_credits`. `p_irregular`, `defer_base` and `defer_slope` control course deferral. `drop_terms`, `drop_base` and `drop_slope` control withdrawal. `gamma` is the latent grade shift per additional course above `load_ref`. `reliability`, `rho` and `admission_noise` govern the ability share, ability correlation and admission-score noise. `domains` names the ability domains. Without `correlation`, every pair of domains has correlation `rho`. A custom `correlation` must be symmetric and positive semidefinite, with unit diagonal and one row per domain. General ability standardises the mean of the domain abilities, so the mean must have variance above machine precision. `course_order="random"` shuffles eligible courses within each level for every student and term before applying the credit cap, so co-enrolment varies among first-time takers. The default `"plan"` keeps CSV order. The generic defaults disable load effects, deferral, withdrawal and planted pair effects. Other configuration values represent modelling assumptions and require review for use in a different setting.

`recenter` estimates course offsets with separate simulated cohorts and returns a new generator. Offsets target mean latent shifts associated with who enrols, the realised load and any planted pairs. They improve marginal alignment and leave distributional misfit possible. Compare distributions on a fresh cohort and describe validation against independent institutional data only when such data are available. The provided comparison reports counts, means and Wasserstein distance in grade points. A course with zero simulated attempts has a missing simulated mean and distance.

## Result tables

| Table | Fields and interpretation |
| --- | --- |
| `transcripts` | `student`, `term`, `course`, `grade_index` (zero-based), `grade`, `points`, `load` (number of courses), `points_cf` (all active pair shifts removed), `points_cf_load` (direct grade shift from the load term removed). |
| `students` | `student`, `admission`, `irregular`, `general_ability` (latent), `completion_term`, `withdrawal_term`. A term value of `-1` indicates the event did not occur within the horizon. |
| `pair_truth` | `student`, `term`, `course`, `course_a`, `course_b`, `points`, `points_cf_pair`, `effect_points`. For each configured pair, two rows identify the effect on the co-enrolled attempts. A zero shift supplies a known null. A pair with no co-enrolments supplies zero rows. |

Pair shifts are symmetric and additive on the latent scale, in units of each course's fitted latent standard deviation. `points_cf_pair` removes only the specified pair shift. The counterfactual calculations hold the realised course registration, load, offset, ability and residual draws fixed. The load contrast sets the direct load coefficient to zero for the grade calculation while retaining the active pair shifts. The contrasts measure direct effects for the realised schedule. Changes in prerequisites, progression after a different grade, and feasible alternative schedules require a separate intervention model. The grade-point contrasts of overlapping pairs need not add up because thresholding is nonlinear.

Use the observable columns for fitting or testing a method. Keep counterfactual outcomes and latent ability for evaluation. For the co-enrollee estimand used in the notebook, average `effect_points` over both course attempts in the configured pair. Average across independent cohorts to study estimator bias and compare confidence intervals against a prespecified simulated target with small Monte Carlo uncertainty.

With the original domain and ordering choices, version 0.2.1, whose simulation code 0.2.2 keeps unchanged, reproduced version 0.1.0 on 94,822 course attempt rows across two configurations and three seeds. With the archived 46-course configuration, saved parameters and matched seeds, it also agreed with the source implementation on 120,855 attempt rows across cohorts of 38, 300 and 3,000 students. The latter check uses the access-restricted archive cited in [NOTICE.md](NOTICE.md).

The registration model represents a fixed curriculum with all-of prerequisites. The current inputs lack alternatives among electives, co-requisites, term-specific course availability and seat limits. Counts identify marginal grade distributions, so assumptions about cross-course dependence, progression and causal mechanisms need separate evidence. See `NOTICE.md` for source attribution and `LICENSE` for the software terms.

## Reproduce the Computer Science checks

From the repository root after installation, run:

```sh
python validation/cs_grade_validation.py --check-registration
```

The script fits a grade model on the development counts and compares it with
the observed development frequencies for the same courses. It scores both
against the holdout grade distributions on the programme's five-point scale.
The mean error in course averages gives each of the 33 courses equal weight.
The reported distance is the median course-level Wasserstein distance.

`validation/cs_143310_split_counts.csv` has one row per split and course, with
one count column per grade. One cohort supplied 35 development students and 18
holdout students. All attempts for a student stay in that student's group.
The comparison includes courses with at least 10 development grades and five
holdout grades. The split counts are aggregate grade frequencies by course and group, with no
student identifiers. Student records remain with the institution.

`validation/cs_143310_core_plan.csv` represents 40 courses with documented
course-level requirements. The optional registration check generates two
synthetic cohorts of 200 students, one per ordering rule. It checks the
20-credit term cap, minimum course levels and prior passes in prerequisites.
This is a check of the encoded rules for the documented subset.

With authorised local copies of the original extract and crosswalk, regenerate
the split counts in memory and repeat the comparison:

```sh
python validation/cs_grade_validation.py --student-records /path/to/cs_students_gradesv2.csv --plan-crosswalk /path/to/CS_143310_Plan_Crosswalk.csv
```

The code is MIT-licensed. The `NOTICE.md` source DOI identifies the archived
implementation on which the reusable package is based.
