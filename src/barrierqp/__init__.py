"""Mehrotra predictor-corrector solver for dense strictly convex QPs in JAX."""

from .solver import Result, Solver

__all__ = ["Solver", "Result"]
