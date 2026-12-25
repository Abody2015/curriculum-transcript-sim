"""Simulate registration, grades and direct effects of course co-enrolment."""

from copy import copy
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
from numbers import Integral

import numpy as np
import pandas as pd
from scipy.special import expit

from .calibration import _read_counts, _read_csv


@dataclass(frozen=True)
class Config:
    """Registration and grade assumptions for one simulated scenario."""

    n_terms: int = 12
    max_credits: int = 20
    reliability: float = 0.60
    rho: float = 0.90
    gamma: float = 0.0
    load_ref: float = 6.0
    p_irregular: float = 0.0
    defer_base: float = -1.0
    defer_slope: float = -0.8
    admission_noise: float = 1.0
    drop_terms: int = 0
    drop_base: float = -2.54
    drop_slope: float = -1.0
    domains: tuple[str, ...] = ("technical", "managerial")
    correlation: tuple[tuple[float, ...], ...] | None = None
    course_order: str = "plan"

    def __post_init__(self):
        _positive_integer(self.n_terms, "n_terms")
        _positive_integer(self.max_credits, "max_credits")
        if (not isinstance(self.drop_terms, Integral) or isinstance(self.drop_terms, bool) or
                not 0 <= self.drop_terms < self.n_terms):
            raise ValueError("drop_terms must be an integer from zero to n_terms minus one")
        if not 0 <= self.reliability <= 1 or not 0 <= self.p_irregular <= 1:
            raise ValueError("reliability and p_irregular must be in [0, 1]")
        if not -1 < self.rho <= 1:
            raise ValueError("rho must be in (-1, 1]")
        if not np.isfinite([self.gamma, self.load_ref, self.defer_base, self.defer_slope,
                            self.admission_noise, self.drop_base, self.drop_slope]).all():
            raise ValueError("Model coefficients must be finite")
        if self.admission_noise < 0 or self.load_ref < 0:
            raise ValueError("admission_noise and load_ref must be nonnegative")
        domains = tuple(self.domains)
        if (not domains or any(not isinstance(d, str) or not d.strip() or d == "general" for d in domains)
                or len(set(domains)) != len(domains)):
            raise ValueError("domains must be distinct nonempty names other than 'general'")
        object.__setattr__(self, "domains", domains)
        if self.correlation is not None:
            matrix = np.asarray(self.correlation, dtype=float)
            if (matrix.shape != (len(domains), len(domains)) or not np.isfinite(matrix).all()
                    or not np.allclose(matrix, matrix.T) or not np.allclose(np.diag(matrix), 1)):
                raise ValueError("correlation must be a symmetric matrix with unit diagonal, one row per domain")
            object.__setattr__(self, "correlation", tuple(tuple(float(x) for x in row) for row in matrix))
        covariance = self.ability_covariance()
        if np.linalg.eigvalsh(covariance).min() < -1e-10:
            raise ValueError("The domain correlation matrix must be positive semidefinite")
        if covariance.mean() <= np.finfo(float).eps:
            raise ValueError("The variance of mean domain ability must be positive")
        if self.course_order not in ("plan", "random"):
            raise ValueError("course_order must be 'plan' or 'random'")

    def ability_covariance(self):
        """Correlation matrix of the domain abilities, equicorrelated with rho unless given."""

        if self.correlation is not None:
            return np.array(self.correlation)
        matrix = np.full((len(self.domains), len(self.domains)), float(self.rho))
        np.fill_diagonal(matrix, 1.0)
        return matrix


@dataclass(frozen=True)
class PairEffect:
    """A symmetric shift in course-specific latent standard deviations."""

    course_a: str
    course_b: str
    shift: float

    def __post_init__(self):
        if any(not isinstance(code, str) or not code.strip() for code in (self.course_a, self.course_b)):
            raise ValueError("Pair effects require two nonempty course codes")
        if self.course_a == self.course_b or not np.isfinite(self.shift):
            raise ValueError("Pair effects require distinct courses and a finite shift")


@dataclass(frozen=True)
class SimulationResult:
    """Course attempts, cohort attributes and paired contrasts for one draw."""

    transcripts: pd.DataFrame
    students: pd.DataFrame
    pair_truth: pd.DataFrame


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _read_plan(path, max_credits, domains):
    plan = _read_csv(path, ("code", "level", "credits", "prereqs"))
    for name in ("level", "credits"):
        values = pd.to_numeric(plan[name], errors="coerce").to_numpy(dtype=float)
        if (not np.isfinite(values).all() or (values < 1).any() or
                (values != np.floor(values)).any() or (values >= 2**63).any()):
            raise ValueError(f"{name} must contain positive integers")
        plan[name] = values.astype(np.int64)
    if (plan["credits"] > max_credits).any():
        raise ValueError("Every course must fit within the per-term credit cap")
    if "domain" not in plan:
        plan["domain"] = "general"
    plan["domain"] = plan["domain"].map(str).str.strip().replace("", "general")
    allowed = (*domains, "general")
    if not plan["domain"].isin(allowed).all():
        unknown = sorted(set(plan["domain"]) - set(allowed))
        raise ValueError(f"Unknown domains {', '.join(unknown)}; declare them in Config.domains")

    plan = plan.sort_values("level", kind="stable")
    prerequisites = {
        code: tuple(dict.fromkeys(p.strip() for p in str(raw).split(";") if p.strip()))
        for code, raw in zip(plan["code"], plan["prereqs"])
    }
    unknown = {p for parts in prerequisites.values() for p in parts if p not in prerequisites}
    if unknown:
        raise ValueError(f"Undefined prerequisite codes: {', '.join(sorted(unknown))}")
    try:
        TopologicalSorter(prerequisites).prepare()
    except CycleError as exc:
        raise ValueError(f"The curriculum has a prerequisite cycle: {' -> '.join(exc.args[1])}") from exc
    return plan, prerequisites


def _combine_rows(frames, columns):
    if frames:
        return pd.concat(frames, ignore_index=True)
    return pd.DataFrame({name: pd.Series(dtype=dtype) for name, dtype in columns.items()})


_TRANSCRIPT_COLUMNS = {
    "student": "int64", "term": "int64", "course": "object", "grade_index": "int64",
    "grade": "object", "points": "float64", "load": "int64", "points_cf": "float64",
    "points_cf_load": "float64",
}
_TRUTH_COLUMNS = {
    "student": "int64", "term": "int64", "course": "object", "course_a": "object",
    "course_b": "object", "points": "float64", "points_cf_pair": "float64", "effect_points": "float64",
}


class TranscriptGenerator:
    """Apply a calibrated grade model to a curriculum supplied as CSV."""

    def __init__(self, plan_path, calibration, *, config=Config(), pair_effects=()):
        plan, prerequisites = _read_plan(plan_path, config.max_credits, config.domains)
        self._config = config
        self._scale = calibration.scale
        self._thresholds = np.array(calibration.thresholds)
        self._grade_points = np.array(calibration.scale.points)
        self._grade_labels = np.array(calibration.scale.labels, dtype=object)
        self._pass_index = calibration.scale.labels.index(calibration.scale.pass_label)
        self._codes = plan["code"].to_numpy()
        self._levels = plan["level"].to_numpy()
        self._credits = plan["credits"].to_numpy()
        self._domains = plan["domain"].to_numpy()
        index = {code: i for i, code in enumerate(self._codes)}
        unknown = calibration.courses.keys() - index.keys()
        if unknown:
            raise ValueError(f"Calibrated course codes missing from plan: {', '.join(sorted(unknown))}")
        self._prerequisites = [(index[c], [index[p] for p in ps]) for c, ps in prerequisites.items() if ps]
        courses = calibration.courses
        median_mu = np.median([p.mu for p in courses.values()])
        median_sigma = np.median([p.sigma for p in courses.values()])
        self._mu = np.array([courses[c].mu if c in courses else median_mu for c in self._codes])
        self._sigma = np.array([courses[c].sigma if c in courses else median_sigma for c in self._codes])
        self._offsets = np.zeros(len(self._codes))
        self._pairs = []
        seen_pairs = set()
        for pair in pair_effects:
            a, b = sorted((pair.course_a, pair.course_b))
            if a not in index or b not in index:
                raise ValueError(f"Unknown course in pair {a}, {b}")
            if (a, b) in seen_pairs:
                raise ValueError(f"Duplicate pair effect for {a}, {b}")
            seen_pairs.add((a, b))
            self._pairs.append((index[a], index[b], pair.shift))

    def simulate(self, n_students, *, seed=None):
        """Draw a fresh cohort and compute counterfactuals for its realised schedule."""

        _positive_integer(n_students, "n_students")
        result, _, _ = self._draw(n_students, np.random.default_rng(seed), self._offsets, collect=True)
        return result

    def recenter(self, n_students=20000, *, passes=3, seed=0):
        """Return a generator with offsets estimated for the current scenario."""

        _positive_integer(n_students, "n_students")
        _positive_integer(passes, "passes")
        rng = np.random.default_rng(seed)
        offsets = self._offsets
        for _ in range(passes):
            _, sums, counts = self._draw(n_students, rng, offsets, collect=False)
            offsets = -sums / np.maximum(counts, 1)
        centered = copy(self)
        centered._offsets = offsets
        return centered

    def compare_distributions(self, result, counts_path):
        """Compare simulated grades with training or separate aggregate grade counts."""

        codes, counts = _read_counts(counts_path, self._scale)
        unknown = set(codes) - set(self._codes)
        if unknown:
            raise ValueError(f"Comparison course codes missing from plan: {', '.join(sorted(unknown))}")
        simulated = (result.transcripts.groupby(["course", "grade_index"]).size().unstack(fill_value=0)
                     .reindex(index=codes, columns=range(len(self._grade_points)), fill_value=0))
        simulated = simulated.to_numpy(dtype=float)
        n_obs = counts.sum(axis=1)
        n_sim = simulated.sum(axis=1)
        observed = counts / n_obs[:, None]
        fitted = simulated / np.where(n_sim > 0, n_sim, np.nan)[:, None]
        cumulative_diff = np.cumsum(observed - fitted, axis=1)[:, :-1]
        return pd.DataFrame({
            "course": codes, "n_observed": n_obs.astype(int), "n_simulated": n_sim.astype(int),
            "observed_mean_points": observed @ self._grade_points,
            "simulated_mean_points": fitted @ self._grade_points,
            "wasserstein_points": np.abs(cumulative_diff) @ np.diff(self._grade_points),
        })

    def _draw(self, n, rng, offsets, *, collect):
        cfg = self._config
        n_courses = len(self._codes)
        covariance = cfg.ability_covariance()
        k = len(cfg.domains)
        ability = rng.multivariate_normal(np.zeros(k), covariance, size=n)
        if cfg.correlation is None:
            general = ability.mean(axis=1) / np.sqrt((1 + (k - 1) * cfg.rho) / k)
        else:
            general = ability.mean(axis=1) / np.sqrt(covariance.sum() / k**2)
        admission = general + cfg.admission_noise * rng.standard_normal(n)
        irregular = rng.random(n) < cfg.p_irregular
        p_defer = expit(cfg.defer_base + cfg.defer_slope * general)
        p_drop = expit(cfg.drop_base + cfg.drop_slope * general)
        theta = np.repeat(general[:, None], n_courses, axis=1)
        for d, name in enumerate(cfg.domains):
            columns = self._domains == name
            theta[:, columns] = ability[:, [d]]
        student_component = np.sqrt(cfg.reliability) * theta
        passed = np.zeros((n, n_courses), dtype=bool)
        active = np.ones(n, dtype=bool)
        completion = np.full(n, -1)
        withdrawal = np.full(n, -1)
        totals = np.zeros(n_courses)
        counts = np.zeros(n_courses)
        transcripts, pair_rows = [], []

        for term in range(1, cfg.n_terms + 1):
            if 1 < term <= cfg.drop_terms + 1:
                drop = rng.random(n) < p_drop
                withdrawal[active & (completion < 0) & drop] = term
                active &= ~drop
            eligible = ~passed & (self._levels <= term) & active[:, None]
            for course, requirements in self._prerequisites:
                eligible[:, course] &= passed[:, requirements].all(axis=1)
            defer = irregular[:, None] & (rng.random((n, n_courses)) < p_defer[:, None])
            registered = eligible & ~defer
            if cfg.course_order == "random":
                order = np.argsort(self._levels + rng.random((n, n_courses)), axis=1, kind="stable")
                in_order = np.take_along_axis(registered, order, axis=1)
                keep = np.cumsum(in_order * self._credits[order], axis=1) <= cfg.max_credits
                np.put_along_axis(registered, order, in_order & keep, axis=1)
            else:
                registered &= np.cumsum(registered * self._credits, axis=1) <= cfg.max_credits
            if not registered.any():
                continue

            load = registered.sum(axis=1)
            noise = np.sqrt(1 - cfg.reliability) * rng.standard_normal((n, n_courses))
            load_shift = float(cfg.gamma) * (load - cfg.load_ref)
            extra = np.repeat(load_shift[:, None], n_courses, axis=1)
            shift_total = np.zeros((n, n_courses)) if collect else None
            co_enrolments = []
            for a, b, shift in self._pairs:
                members = np.flatnonzero(registered[:, a] & registered[:, b])
                extra[members, a] += shift
                extra[members, b] += shift
                if collect and members.size:
                    shift_total[members, a] += shift
                    shift_total[members, b] += shift
                    co_enrolments.append((a, b, shift, members))

            if not collect:
                totals += np.where(registered, extra + student_component, 0).sum(axis=0)
                counts += registered.sum(axis=0)
            latent = self._mu + self._sigma * (student_component + noise + extra + offsets)
            student_ids, course_ids = np.nonzero(registered)
            scores = latent[student_ids, course_ids]
            grades = np.searchsorted(self._thresholds, scores)
            passing = grades >= self._pass_index
            passed[student_ids[passing], course_ids[passing]] = True
            completed_now = (completion < 0) & passed.all(axis=1)
            completion[completed_now] = term
            if collect:
                removed = self._sigma[course_ids] * shift_total[student_ids, course_ids]
                full_cf = np.searchsorted(self._thresholds, scores - removed)
                without_load = scores - self._sigma[course_ids] * load_shift[student_ids]
                load_cf = np.searchsorted(self._thresholds, without_load)
                transcripts.append(pd.DataFrame({
                    "student": student_ids, "term": term, "course": self._codes[course_ids],
                    "grade_index": grades, "grade": self._grade_labels[grades],
                    "points": self._grade_points[grades], "load": load[student_ids],
                    "points_cf": self._grade_points[full_cf], "points_cf_load": self._grade_points[load_cf],
                }))
                for a, b, shift, members in co_enrolments:
                    pair_rows.append(self._pair_contrasts(latent, term, a, b, shift, members))

        if not collect:
            return None, totals, counts
        students = pd.DataFrame({
            "student": np.arange(n), "admission": admission, "irregular": irregular,
            "general_ability": general, "completion_term": completion, "withdrawal_term": withdrawal,
        })
        return SimulationResult(_combine_rows(transcripts, _TRANSCRIPT_COLUMNS), students,
                                _combine_rows(pair_rows, _TRUTH_COLUMNS)), totals, counts

    def _pair_contrasts(self, latent, term, a, b, shift, members):
        courses = np.tile([a, b], len(members))
        students = np.repeat(members, 2)
        scores = latent[students, courses]
        observed = self._grade_points[np.searchsorted(self._thresholds, scores)]
        pair_cf = self._grade_points[np.searchsorted(self._thresholds, scores - shift * self._sigma[courses])]
        return pd.DataFrame({
            "student": students, "term": term, "course": self._codes[courses],
            "course_a": self._codes[a], "course_b": self._codes[b], "points": observed,
            "points_cf_pair": pair_cf, "effect_points": observed - pair_cf,
        })
