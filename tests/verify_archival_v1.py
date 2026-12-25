"""Compare the packaged model with an unpacked v1 Zenodo replication archive."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from transcript_sim import Calibration, Config, CourseParameters, PairEffect, TranscriptGenerator, calibrate


def verify(source):
    sys.path.insert(0, str(source))
    from generator import Config as OriginalConfig, Generator as OriginalGenerator

    source_plan = source / "data" / "study_plan.csv"
    params_path = source / "results" / "calibrated_parameters.json"
    counts_file = source / "data" / "calibration_targets.csv"
    cfg = OriginalConfig(params_path=str(params_path))
    original = OriginalGenerator(plan_path=source_plan, cfg=cfg)
    saved = json.loads(params_path.read_text(encoding="utf-8"))
    calibration = Calibration(tuple(saved["tau"]), {
        code: CourseParameters(params["mu"], params["sigma"])
        for code, params in saved["courses"].items()
    })
    config = Config(n_terms=cfg.n_terms, max_credits=cfg.max_credits, reliability=cfg.reliability, rho=cfg.rho,
                    gamma=cfg.gamma, load_ref=cfg.load_ref, p_irregular=cfg.p_irregular, defer_base=cfg.defer_base,
                    defer_slope=cfg.defer_slope, admission_noise=cfg.admission_noise, drop_terms=cfg.drop_terms,
                    drop_base=cfg.drop_base, drop_slope=cfg.drop_slope)
    pairs = [PairEffect(a, b, shift) for (a, b), shift in cfg.planted.items()]

    with TemporaryDirectory() as directory:
        plan = Path(directory) / "plan.csv"
        pd.read_csv(source_plan).assign(domain=original.domain).to_csv(plan, index=False)
        original.recenter(n=4000, passes=3, seed=0)
        packaged = TranscriptGenerator(plan, calibration, config=config, pair_effects=pairs).recenter(4000, seed=0)
        comparisons = []
        for size, seed in ((38, 2026), (300, 17), (3000, 42)):
            old_attempts, old_students = original.simulate(size, np.random.default_rng(seed))
            baseline = old_attempts.assign(course=np.asarray(original.codes)[old_attempts.course])
            baseline = baseline.rename(columns={"grade": "grade_index"})
            result = packaged.simulate(size, seed=seed)
            pd.testing.assert_frame_equal(baseline, result.transcripts[baseline.columns], check_dtype=False)
            np.testing.assert_array_equal(old_students.graduated_by_term >= 0, result.students.completion_term >= 0)
            fields = ["student", "admission", "irregular", "general_ability"]
            pd.testing.assert_frame_equal(old_students[fields], result.students[fields])
            comparisons.append({"students": size, "attempts_equal": len(baseline), "seed": seed})

        refit = calibrate(counts_file)
        refitted = TranscriptGenerator(plan, refit, config=config, pair_effects=pairs).recenter(20000, seed=0)
        fit = refitted.compare_distributions(refitted.simulate(20000, seed=2026), counts_file)

    historical = pd.read_csv(source / "results" / "validation_out_of_sample_1440.csv")
    return {
        "comparisons": comparisons,
        "refit_median_w1": fit.wasserstein_points.median(),
        "refit_max_abs_mean_difference": (fit.observed_mean_points - fit.simulated_mean_points).abs().max(),
        "original_holdout_in_interval": int(historical.inside_95.sum()),
        "original_holdout_count": len(historical),
        "original_holdout_mean_absolute_error": (historical.model_mean - historical.obs_mean_1440).abs().mean(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_source", type=Path, help="Unpacked v1 directory containing the original generator.py")
    args = parser.parse_args()
    print(json.dumps(verify(args.archive_source.resolve()), indent=2))
