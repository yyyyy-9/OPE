"""Backward-compatible facade re-exporting OPE semantic builder, geometry audit, inspect, and interferometry tools."""
from __future__ import annotations

from .agent_builder import (
    _COMMON_MATERIALS,
    _aligned_rotation_deg,
    _clean_float,
    _coerce_coating_arg,
    _ensure_material,
    _probe_chief_ray,
    _rotation_matrix_to_active_deg,
    _solve_symmetric_lens,
    _source_chief_ray,
    add_element,
    auto_focus_detector,
    diagnose_zero_hits,
    extra_system_templates,
)
from .agent_inspect import inspect_system
from .agent_interferometry import _save_interferometry_plot, analyze_interferometry_tool
from .geometry_audit import (
    _audit_normalized_model,
    _audit_ray_events,
    _coerce_to_normalized_model,
    _probe_field_rays,
    audit_optical_geometry,
    diagnose_cli_error,
    load_model_or_zmx,
)

__all__ = [
    '_COMMON_MATERIALS',
    '_aligned_rotation_deg',
    '_audit_normalized_model',
    '_audit_ray_events',
    '_clean_float',
    '_coerce_coating_arg',
    '_coerce_to_normalized_model',
    '_ensure_material',
    '_probe_chief_ray',
    '_probe_field_rays',
    '_rotation_matrix_to_active_deg',
    '_save_interferometry_plot',
    '_solve_symmetric_lens',
    '_source_chief_ray',
    'add_element',
    'analyze_interferometry_tool',
    'audit_optical_geometry',
    'auto_focus_detector',
    'diagnose_cli_error',
    'diagnose_zero_hits',
    'extra_system_templates',
    'inspect_system',
    'load_model_or_zmx',
]
