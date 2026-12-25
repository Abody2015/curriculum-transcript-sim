"""Grade calibration checks on two public data sets from other institutions.

Usage:
    python validation/external/external_validation.py --facom DIR --illinois uiuc-gpa-dataset.csv [--output DIR]

FACOM: student-level results of the Information Systems programme at the Federal University of
Uberlandia, 2009-2019 (Mendeley Data, doi:10.17632/vggp27d2t5.2, CC BY 4.0). DIR holds the extracted
EXPORTA_*.csv files. Only results that join to EXPORTA_TURMA carry a course code; these are the 20 GSI
courses taught by the programme.

Illinois: section-level letter-grade counts for the University of Illinois Urbana-Champaign, compiled
from Freedom of Information Act requests (github.com/wadefagen/datasets, file gpa/uiuc-gpa-dataset.csv,
commit "dataset update for sp26 and su26", 110,326 rows; SHA-256 below). A different file version is
accepted with a warning, since results then differ. Undergraduate-numbered CS courses below 500 are pooled
over sections in each autumn and spring term.

Three checks are run with the package's ordinal calibration and with raw calibration frequencies:
  1. FACOM held-out students: one random half of the students calibrates, the other half is scored.
  2. FACOM drift: calibration on 2009-2013, scored against each course-year from 2014 to 2019.
  3. Illinois drift and pandemic terms: calibration on 2018/19, scored against every autumn and spring
     term from autumn 2014 to spring 2026.
Each gap is compared with the gap expected from sampling alone, obtained by drawing the holdout size
from the calibration frequencies.
"""
import argparse
import json
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

from transcript_sim import GradeScale, calibrate

SEED = 20261221
ILLINOIS_SHA256 = "7e00a38b6c05c3989342a6580f95965f903e753c66687d5b7d3ed0764080f855"
NOISE_DRAWS = 2000

FACOM_SCALE = GradeScale(labels=("0-39", "40-59", "60-69", "70-79", "80-89", "90-100"),
                         points=(2.0, 5.0, 6.5, 7.5, 8.5, 9.5), pass_label="60-69")
FACOM_BINS = [0, 40, 60, 70, 80, 90, 101]
FACOM_GRADED = ("Aprovado", "Reprovado", "Reprovado RM")
# The sensitivity run adds failures for absence at their recorded final marks, which are not always
# in the lowest band.
FACOM_ABSENCE = "Reprovado por Freqüência"

# A+ and A both carry 4.0 at Illinois, so they are merged.
ILLINOIS_SCALE = GradeScale(labels=("F", "Dm", "D", "Dp", "Cm", "C", "Cp", "Bm", "B", "Bp", "Am", "A"),
                            points=(0, 0.67, 1, 1.33, 1.67, 2, 2.33, 2.67, 3, 3.33, 3.67, 4), pass_label="Dm")
ILLINOIS_COLUMNS = {"F": ["F"], "Dm": ["D-"], "D": ["D"], "Dp": ["D+"], "Cm": ["C-"], "C": ["C"], "Cp": ["C+"],
                    "Bm": ["B-"], "B": ["B"], "Bp": ["B+"], "Am": ["A-"], "A": ["A+", "A"]}
CALIBRATION_TERMS = ("2018-fa", "2019-sp")
PANDEMIC_TERMS = ("2020-sp", "2020-fa", "2021-sp")


def fit_predictions(calibration_counts, scale):
    """Return ordinal and empirical grade probabilities for each calibration course."""
    fit = calibrate(StringIO(calibration_counts.to_csv(index_label="code")), scale=scale)
    thresholds = np.array(fit.thresholds)
    out = {}
    for code, row in calibration_counts.iterrows():
        p = fit.courses[code]
        out[code] = {"ordinal_grade_model": np.diff(ndtr((thresholds - p.mu) / p.sigma), prepend=0, append=1),
                     "calibration_frequencies": row.to_numpy(float) / row.sum()}
    return out


def score_cells(holdout, predictions, scale, rng, keys):
    """Score each holdout row against both predictions and against sampling noise."""
    points = np.array(scale.points)
    rows = []
    for idx, counts in holdout.iterrows():
        code = idx[0] if isinstance(idx, tuple) else idx
        if code not in predictions:
            continue
        n = int(counts.sum())
        observed = counts.to_numpy(float) / n
        empirical = predictions[code]["calibration_frequencies"]
        draws = rng.multinomial(n, empirical, size=NOISE_DRAWS) / n
        noise = np.abs((draws - empirical) @ points)
        for method, q in predictions[code].items():
            gap = float((observed - q) @ points)
            rows.append({**dict(zip(keys, idx if isinstance(idx, tuple) else (idx,))), "method": method,
                         "n_holdout": n, "observed_mean": float(observed @ points), "predicted_mean": float(q @ points),
                         "signed_gap": gap, "abs_gap": abs(gap),
                         "wasserstein": float(np.abs(np.cumsum(observed - q)[:-1]) @ np.diff(points)),
                         "sampling_abs_gap": float(noise.mean()),
                         "gap_exceeds_sampling_95": bool(abs(gap) > np.quantile(noise, 0.95))})
    return pd.DataFrame(rows)


def load_facom(directory, include_absence=False):
    d = Path(directory)
    results = pd.read_csv(d / "EXPORTA_RESULTADO.csv", sep=";", encoding="latin1")
    offerings = pd.read_csv(d / "EXPORTA_TURMA.csv", sep=";", encoding="latin1")
    data = results.merge(offerings, on="ID_TURMA", how="inner")
    keep = list(FACOM_GRADED) + ([FACOM_ABSENCE] if include_absence else [])
    data = data[data.SITUACAO_FINAL.isin(keep) & data.MEDIA_FINAL.notna()].copy()
    data["grade"] = pd.cut(data.MEDIA_FINAL, FACOM_BINS, right=False, labels=list(FACOM_SCALE.labels))
    data["year"] = data.ANO.astype(int)
    return data.rename(columns={"COD_DISC": "code", "ID_MATRICULA": "student"})


def counts_by(data, keys, labels):
    return (data.groupby([*keys, "grade"], observed=False).size().unstack(fill_value=0)
            .reindex(columns=list(labels), fill_value=0))


def facom_checks(directory, rng, include_absence=False, split=None):
    """Run the FACOM checks. ``split`` = (development, students) fixes the student split of the main run;
    the sensitivity run then keeps only those students, so only the added attempts differ."""
    data = load_facom(directory, include_absence)
    labels = FACOM_SCALE.labels
    if split is None:
        students = rng.permutation(np.sort(data.student.unique()))
        development = set(students[: len(students) // 2])
        split = (development, set(students))
    else:
        development = split[0]
        data = data[data.student.isin(split[1])]
    dev = counts_by(data[data.student.isin(development)], ["code"], labels)
    hold = counts_by(data[~data.student.isin(development)], ["code"], labels)
    eligible = dev.index[(dev.sum(axis=1) >= 10) & (hold.reindex(dev.index).sum(axis=1) >= 10)]
    split_scores = score_cells(hold.loc[eligible], fit_predictions(dev.loc[eligible], FACOM_SCALE), FACOM_SCALE, rng,
                               ["code"])
    split_scores["check"] = "held_out_students"

    early = counts_by(data[data.year <= 2013], ["code"], labels)
    early = early[early.sum(axis=1) >= 30]
    later = counts_by(data[data.year >= 2014], ["code", "year"], labels)
    later = later[later.sum(axis=1) >= 10]
    drift = score_cells(later, fit_predictions(early, FACOM_SCALE), FACOM_SCALE, rng, ["code", "year"])
    drift["check"] = "drift_2009_13_to_later_years"
    meta = {"attempts": int(len(data)), "students": int(data.student.nunique()), "courses": int(data.code.nunique()),
            "split_courses": int(len(eligible)), "drift_calibration_courses": int(len(early)),
            "drift_course_years": int(later.index.size)}
    return pd.concat([split_scores, drift], ignore_index=True), meta, split


def load_illinois(path):
    import hashlib, warnings
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if digest != ILLINOIS_SHA256:
        warnings.warn(f"{path} differs from the file version used in the article (SHA-256 {digest[:12]}...)")
    g = pd.read_csv(path, encoding_errors="replace")
    g = g[(g.Subject == "CS") & (g.Number < 500) & g.Term.isin(["Fall", "Spring"])]
    counts = pd.DataFrame({label: g[cols].sum(axis=1) for label, cols in ILLINOIS_COLUMNS.items()})
    counts["code"] = "CS" + g.Number.astype(str)
    counts["term"] = g.YearTerm
    return counts.groupby(["code", "term"]).sum()


def illinois_checks(path, rng):
    counts = load_illinois(path)
    terms = counts.index.get_level_values("term")
    calibration = counts[terms.isin(CALIBRATION_TERMS)].groupby("code").sum()
    calibration = calibration[calibration.sum(axis=1) >= 30]
    holdout = counts[~terms.isin(CALIBRATION_TERMS) & (terms >= "2014-fa")]
    holdout = holdout[holdout.sum(axis=1) >= 10]
    scored = score_cells(holdout, fit_predictions(calibration, ILLINOIS_SCALE), ILLINOIS_SCALE, rng, ["code", "term"])
    year = scored.term.str[:4].astype(int) + np.where(scored.term.str.endswith("fa"), 0.5, 0.0)
    scored["years_from_calibration"] = np.where(year < 2018.5, 2018.5 - year, year - 2019.0)
    scored["regime"] = np.select([scored.term.isin(PANDEMIC_TERMS), year < 2018.5],
                                 ["pandemic", "in_person_before"], "in_person_after")
    scored["check"] = "illinois_drift"
    meta = {"calibration_courses": int(len(calibration)), "calibration_grades": int(calibration.to_numpy().sum()),
            "holdout_course_terms": int(holdout.index.size)}
    return scored, meta


def summarise(frame, by):
    return (frame.groupby(by).agg(cells=("abs_gap", "size"), grades=("n_holdout", "sum"),
                                 mean_abs_gap=("abs_gap", "mean"), mean_signed_gap=("signed_gap", "mean"),
                                 median_wasserstein=("wasserstein", "median"),
                                 sampling_abs_gap=("sampling_abs_gap", "mean"),
                                 share_beyond_sampling=("gap_exceeds_sampling_95", "mean")).reset_index())


def main(args):
    rng = np.random.default_rng(SEED)
    facom, facom_meta, facom_split = facom_checks(args.facom, rng)
    facom_abs, facom_abs_meta, _ = facom_checks(args.facom, np.random.default_rng(SEED + 1), include_absence=True,
                                                split=facom_split)
    facom_meta["absence_sensitivity"] = {"attempts": facom_abs_meta["attempts"],
                                         "students": facom_abs_meta["students"], "split": "fixed from main run"}
    illinois, illinois_meta = illinois_checks(args.illinois, rng)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    facom.to_csv(out / "facom_cells.csv", index=False, float_format="%.6f")
    illinois.to_csv(out / "illinois_cells.csv", index=False, float_format="%.6f")
    s1 = summarise(facom, ["check", "method"])
    s1_abs = summarise(facom_abs, ["check", "method"]).assign(sensitivity="absence_failures_included")
    s2 = summarise(facom[facom.check.str.startswith("drift")], ["method", "year"])
    s3 = summarise(illinois, ["method", "regime"])
    s4 = summarise(illinois, ["method", "term"])
    for name, table in [("facom_summary", s1), ("facom_summary_absence_included", s1_abs), ("facom_by_year", s2),
                        ("illinois_by_regime", s3), ("illinois_by_term", s4)]:
        table.to_csv(out / f"{name}.csv", index=False, float_format="%.6f")
    (out / "external_run_details.json").write_text(json.dumps({"seed": SEED, "noise_draws": NOISE_DRAWS, "illinois_sha256": ILLINOIS_SHA256,
                                                                "facom": facom_meta, "illinois": illinois_meta}, indent=2) + "\n")
    pd.set_option("display.width", 220)
    for name, t in [("FACOM", s1), ("FACOM, absence failures included", s1_abs), ("FACOM by year", s2),
                    ("Illinois by regime", s3), ("Illinois by term", s4)]:
        print(f"\n{name}\n" + t.round(3).to_string(index=False))
    print(facom_meta, illinois_meta)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--facom", type=Path, required=True)
    ap.add_argument("--illinois", type=Path, required=True)
    ap.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "results")
    main(ap.parse_args())
