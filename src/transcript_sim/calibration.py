"""Fit a shared-threshold ordinal probit model to aggregate grade counts."""

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm


@dataclass(frozen=True)
class GradeScale:
    """Grade labels and points in increasing order, with the first passing label."""

    labels: tuple[str, ...] = ("F", "D", "Dp", "C", "Cp", "B", "Bp", "A", "Ap")
    points: tuple[float, ...] = (1, 2, 2.5, 3, 3.5, 4, 4.5, 4.75, 5)
    pass_label: str = "D"

    def __post_init__(self):
        labels = tuple(self.labels)
        points = tuple(float(x) for x in self.points)
        if len(labels) < 3 or len(labels) != len(points):
            raise ValueError("Provide at least three grades with one point value each")
        if any(not isinstance(label, str) or not label.strip() or label == "code" for label in labels):
            raise ValueError("Grade labels must be nonempty strings other than 'code'")
        if len(set(labels)) != len(labels):
            raise ValueError("Grade labels must be distinct")
        if not np.isfinite(points).all() or not (np.diff(points) > 0).all():
            raise ValueError("Grade points must be finite and strictly increasing")
        if self.pass_label not in labels[1:]:
            raise ValueError("Choose a passing grade above the lowest grade")
        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "points", points)


@dataclass(frozen=True)
class CourseParameters:
    """Location and positive scale of a course's latent grade distribution."""

    mu: float
    sigma: float

    def __post_init__(self):
        if not np.isfinite([self.mu, self.sigma]).all() or self.sigma <= 0:
            raise ValueError("Course parameters require a finite mu and a positive finite sigma")


@dataclass(frozen=True)
class Calibration:
    """Fitted parameters reusable across plans, settings and random seeds."""

    thresholds: tuple[float, ...]
    courses: Mapping[str, CourseParameters]
    scale: GradeScale = field(default_factory=GradeScale)

    def __post_init__(self):
        thresholds = tuple(float(x) for x in self.thresholds)
        if (len(thresholds) != len(self.scale.labels) - 1 or
                not np.isfinite(thresholds).all() or not (np.diff(thresholds) > 0).all()):
            raise ValueError("Provide one fewer threshold than grades, in strictly increasing order")
        if not self.courses:
            raise ValueError("At least one calibrated course is required")
        object.__setattr__(self, "thresholds", thresholds)
        object.__setattr__(self, "courses", MappingProxyType(dict(self.courses)))


def _read_csv(path, required):
    df = pd.read_csv(path, dtype={"code": str}, keep_default_na=False, encoding="utf-8-sig")
    missing = [name for name in required if name not in df]
    if missing:
        raise ValueError(f"{path} is missing columns: {', '.join(missing)}")
    df["code"] = df["code"].str.strip()
    if df.empty or df["code"].eq("").any() or df["code"].duplicated().any():
        raise ValueError(f"{path} must have one row per nonempty, unique course code")
    return df


def _read_counts(path, scale):
    df = _read_csv(path, ("code", *scale.labels))
    try:
        counts = df[list(scale.labels)].to_numpy(dtype=float)
    except ValueError as exc:
        raise ValueError(f"Grade counts in {path} must be numbers") from exc
    if (not np.isfinite(counts).all() or (counts < 0).any() or
            (counts != np.floor(counts)).any() or (counts.sum(axis=1) == 0).any()):
        raise ValueError(f"Grade counts in {path} must be nonnegative integers with a positive row total")
    return df["code"], counts


def _unpack(parameters, course_count):
    edge = course_count - 1
    free_mu, free_log_sigma, cuts = np.split(parameters, [edge, 2 * edge])
    mu = np.append(free_mu, -free_mu.sum())
    sigma = np.exp(np.append(free_log_sigma, -free_log_sigma.sum()))
    thresholds = cuts[0] + np.r_[0.0, np.cumsum(np.exp(cuts[1:]))]
    return mu, sigma, thresholds


def _probabilities(mu, sigma, thresholds):
    standardized = (thresholds[None, :] - mu[:, None]) / sigma[:, None]
    cdf = norm.cdf(standardized)
    return np.diff(cdf, axis=1, prepend=0.0, append=1.0)


def calibrate(counts_path, *, scale=GradeScale()):
    """Estimate course parameters and shared cut points from one CSV row per course."""

    codes, counts = _read_counts(counts_path, scale)
    if (counts.sum(axis=0) == 0).any():
        raise ValueError("Each grade category needs a positive count somewhere in the calibration set")

    course_count, grade_count = counts.shape
    first_cut = -0.25 * (grade_count - 1)
    initial = np.r_[np.zeros(2 * (course_count - 1)), first_cut,
                    np.full(grade_count - 2, np.log(0.5))]

    def negative_log_likelihood(parameters):
        with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
            mu, sigma, thresholds = _unpack(parameters, course_count)
            probabilities = _probabilities(mu, sigma, thresholds)
        if not np.isfinite(probabilities).all():
            return np.inf
        return -(counts * np.log(np.maximum(probabilities, 1e-12))).sum()

    fit = minimize(negative_log_likelihood, initial, method="L-BFGS-B",
                   options={"maxiter": 20000, "maxfun": 200000})
    if not fit.success or not np.isfinite(fit.fun):
        raise RuntimeError(f"Grade calibration did not converge: {fit.message}")
    mu, sigma, thresholds = _unpack(fit.x, course_count)
    return Calibration(tuple(thresholds), {c: CourseParameters(m, s) for c, m, s in zip(codes, mu, sigma)}, scale)
