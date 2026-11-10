"""Residual deletion uses the same first review as original-query refinement.

The review must choose ``remove_residual`` explicitly. The shared executor then
uses the first residual as input, unlike ``refine_query`` which uses the original.
Calling this compatibility entry cannot spend a second correction attempt.
"""

from .residual_query import apply, structural_candidate

__all__ = ["apply", "structural_candidate"]
