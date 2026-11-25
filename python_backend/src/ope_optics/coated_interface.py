"""Power and Jones fields of a specified isotropic coating at a geometric hit."""
from typing import NamedTuple

import numpy as np

from . import coherent
from .anisotropic_grin import eval_coating_response


def coating_spec(parameters):
    """Accept the original SMM key as well as the common per-face coating key."""
    spec = parameters.get('coating')
    return spec if spec is not None else parameters.get('smm_coating')


def reverse_stack(action, incident_medium, ambient_medium):
    """Layers run from exterior to substrate. At a cemented interface use prescription order."""
    before = action.get('medium_before', ambient_medium)
    after = action.get('medium_after', ambient_medium)
    exterior = after if after == ambient_medium else before
    return incident_medium != exterior


class SurfaceResponse(NamedTuple):
    reflectance: np.ndarray
    transmittance: np.ndarray
    reflected_field: np.ndarray | None
    transmitted_field: np.ndarray | None

    @property
    def absorptance(self):
        return np.maximum(0.0, 1.0 - self.reflectance - self.transmittance)


def coated_response(spec, incident, normal, reflected, transmitted, n_in, n_out,
                    wavelength_nm, field=None, *, reverse_layers=False):
    """Evaluate one face for a single ray or a batch. Jones amplitudes are flux normalized."""
    cosine = np.abs(np.sum(incident * normal, axis=-1))
    waves = np.asarray(wavelength_nm)
    if waves.ndim == 0 and np.ndim(reverse_layers) == 0:
        coeff = eval_coating_response(spec, n_in, n_out, cosine, float(waves), reverse_layers=reverse_layers)
    else:
        # A queue of rays at a splitter can mix wavelengths and incident materials.
        waves, n_in, n_out = (np.broadcast_to(value, cosine.shape) for value in (waves, n_in, n_out))
        coeff = {key: np.empty(cosine.shape, dtype=complex) for key in ('r_s', 'r_p', 't_s', 't_p')}
        coeff['tir'] = np.empty(cosine.shape, dtype=bool)
        sides = np.broadcast_to(reverse_layers, cosine.shape)
        for side in np.unique(sides):
            for wave in np.unique(waves[sides == side]):
                select = (waves == wave) & (sides == side)
                group = eval_coating_response(spec, n_in[select], n_out[select], cosine[select],
                                              float(wave), reverse_layers=bool(side))
                for key in coeff:
                    coeff[key][select] = group[key]

    rs, rp = coeff['r_s'], coeff['r_p']
    ts, tp = (np.where(coeff['tir'], 0j, coeff[key]) for key in ('t_s', 't_p'))
    if field is None:
        return SurfaceResponse((np.abs(rs)**2 + np.abs(rp)**2) / 2,
                               (np.abs(ts)**2 + np.abs(tp)**2) / 2, None, None)

    s = np.cross(incident, normal)
    axis = np.eye(3)[np.argmin(np.abs(incident), axis=-1)]
    s = np.where(np.linalg.norm(s, axis=-1, keepdims=True) > 1e-12, s, np.cross(incident, axis))
    s = s / np.linalg.norm(s, axis=-1, keepdims=True)
    es = np.sum(field * s, axis=-1)
    ep = np.sum(field * np.cross(incident, s), axis=-1)
    er = (rs * es)[..., None] * s + (rp * ep)[..., None] * np.cross(reflected, s)
    et = (ts * es)[..., None] * s + (tp * ep)[..., None] * np.cross(transmitted, s)
    power_in = np.maximum(coherent.power(field), 1e-300)
    return SurfaceResponse(coherent.power(er) / power_in, coherent.power(et) / power_in, er, et)
