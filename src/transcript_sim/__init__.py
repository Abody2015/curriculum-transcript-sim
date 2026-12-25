"""Calibrate and simulate curriculum-constrained student transcripts."""

from .calibration import Calibration, CourseParameters, GradeScale, calibrate
from .simulation import Config, PairEffect, SimulationResult, TranscriptGenerator

__all__ = [
    "Calibration",
    "Config",
    "CourseParameters",
    "GradeScale",
    "PairEffect",
    "SimulationResult",
    "TranscriptGenerator",
    "calibrate",
]
