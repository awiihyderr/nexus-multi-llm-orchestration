"""Evaluation framework: declarative cases, harness and report generation.

Intentionally does **not** import :mod:`evals.runner` at package level, so
``python -m evals.runner`` does not load the module twice.
"""

from evals.cases import EvalCase, load_cases

__all__ = ["EvalCase", "load_cases"]
