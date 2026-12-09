"""Shared CPU float64 optical operators. Torch is imported on demand."""
from .models import Aperture, Surface, System, Rays
from .core import trace
from .wavefront import ReferenceSphere, opd, resample_opd
from .ope_adapter import from_ope

__version__ = '0.7.12'
__all__ = ['Aperture', 'Surface', 'System', 'Rays', 'trace', 'ReferenceSphere',
           'opd', 'resample_opd', 'from_ope']
