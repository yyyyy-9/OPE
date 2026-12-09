"""Polarized ray amplitudes for geometric optics, in a global Cartesian basis.

The squared norm is relative ray power, not irradiance on a detector grid.
The phasor convention is exp(-i omega t), with zero propagation phase at launch.
"""
import math

import numpy as np

from .arrays import Arrays
from .illumination import fields
from .interactions import reflect
from .models import rotation_xyz
from .polarization import (
    POLARIZATION_CONVENTION,
    compute_beam_overlap,
    stokes_from_field,
    stokes_to_ellipse,
    summarize_hits_polarization,
    summarize_stokes,
    virtual_analyzer,
    virtual_circular_analyzer,
)


PHASE_SCOPE = 'complex, power-normalized ray amplitude; phase referenced to each source sample at release'
POLARIZATION_SCOPE = 'global Cartesian transverse electric-field components; use a common basis to compare paths'
OPS = Arrays('numpy')


class LaunchField:
    """Map one explicitly specified Jones state to the transverse launch frames."""

    def __init__(self, source, jones_uv):
        pairs = np.array(jones_uv, dtype=float)
        if pairs.shape != (2, 2) or not np.all(np.isfinite(pairs)) or not np.any(pairs):
            raise ValueError('jones_uv requires two finite [re, im] pairs and nonzero polarization')
        pairs /= np.max(np.abs(pairs))
        jones = pairs[:, 0] + 1j * pairs[:, 1]
        self.jones = jones / np.linalg.norm(jones)
        base = rotation_xyz(source['rotation'])
        self.axes = {
            row['id']: base @ rotation_xyz([*row['tilt_deg'], row.get('roll_deg', 0.)])
            for row in fields(source)
        }

    def sample(self, ray):
        k = np.asarray(ray['k'])
        frame = self.axes[ray.get('field_id', 'field_0')]
        u = frame[:, 0] - (frame[:, 0] @ k) * k
        if np.linalg.norm(u) <= 1e-12:
            u = np.cross(frame[:, 1], k)
        u /= np.linalg.norm(u)
        v = np.cross(k, u)
        return math.sqrt(ray['weight']) * (self.jones[0] * u + self.jones[1] * v)


def power(field):
    return np.sum(field.real**2 + field.imag**2, axis=-1)


def propagate(field, distance_opl_mm, wavelength_nm):
    wavelength_mm = wavelength_nm * 1e-6
    cycles = np.remainder(distance_opl_mm, wavelength_mm) / wavelength_mm
    return field * np.exp(2j * np.pi * cycles)[..., None]


def dielectric(field, incident, reflected, transmitted, normal, n_in, n_out):
    """Bare isotropic dielectric boundary, including the complex TIR branch.

    s is common to the three directions and p = k cross s for each direction.
    Transmission amplitudes include the normal-flux impedance factor. Supports
    single vectors and batches along the leading axes.
    """
    if np.all(np.asarray(n_in) == np.asarray(n_out)):
        return np.zeros_like(field), field

    s = np.cross(incident, normal)
    length = np.linalg.norm(s, axis=-1, keepdims=True)
    axis = np.eye(3)[np.argmin(np.abs(incident), axis=-1)]
    s = np.where(length > 1e-12, s, np.cross(incident, axis))
    s /= np.linalg.norm(s, axis=-1, keepdims=True)
    p_in = np.cross(incident, s)
    e_s = np.sum(field * s, axis=-1, keepdims=True)
    e_p = np.sum(field * p_in, axis=-1, keepdims=True)

    cos_in = np.clip(np.abs(np.sum(incident * normal, axis=-1, keepdims=True)), 0., 1.)
    discriminant = 1 - (n_in / n_out)**2 * (1 - cos_in**2)
    cos_out = np.sqrt(discriminant.astype(complex))
    denom_s = n_in * cos_in + n_out * cos_out
    denom_p = n_out * cos_in + n_in * cos_out
    r_s = (n_in * cos_in - n_out * cos_out) / denom_s
    r_p = (n_out * cos_in - n_in * cos_out) / denom_p
    flux = 2 * np.sqrt(n_in * n_out * cos_in * cos_out.real)
    e_reflected = r_s * e_s * s + r_p * e_p * np.cross(reflected, s)
    e_transmitted = (flux / denom_s) * e_s * s + (flux / denom_p) * e_p * np.cross(transmitted, s)
    return e_reflected, e_transmitted


def specular(field, normal, factor):
    """Specified scalar coefficient times the geometrical reflection of E."""
    return factor * reflect(field, normal, OPS)


def transport(field, incident, outgoing):
    """Unitary parallel transport of transverse E from incident to outgoing."""
    incident = np.asarray(incident, dtype=float)
    outgoing = np.asarray(outgoing, dtype=float)
    cos_angle = np.sum(incident * outgoing, axis=-1, keepdims=True)
    axis = np.eye(3)[np.argmin(np.abs(incident), axis=-1)]
    ortho = np.cross(incident, axis)
    ortho /= np.linalg.norm(ortho, axis=-1, keepdims=True)
    denom = np.where(1. + cos_angle > 1e-12, 1. + cos_angle, 1.)
    regular = field - (np.sum(field * outgoing, axis=-1, keepdims=True) / denom) * (incident + outgoing)
    flipped = 2. * np.sum(field * ortho, axis=-1, keepdims=True) * ortho - field
    return np.where(1. + cos_angle > 1e-12, regular, flipped)


def grating(field, incident, outgoing, normal, groove, displacement_mm=None, *,
            order=1, grooves_mm=0.0, te_efficiency=1.0, tm_efficiency=1.0,
            te_phase_rad=0.0, tm_phase_rad=0.0, mode='reflection',
            jones_sp=None, spatial_cycles=None, spatial_phase_rad=None):
    """Unified grating Jones response in the local groove TE/TM basis plus groove spatial phase.

    Supports flat, curved, VLS, and generalized-phase gratings, plus shared (2, 2) or
    per-ray (..., 2, 2) complex scattering Jones matrices in the (s/TE, p/TM) basis.
    """
    incident = np.asarray(incident, dtype=float)
    outgoing = np.asarray(outgoing, dtype=float)
    normal = np.asarray(normal, dtype=float)
    groove = np.asarray(groove, dtype=float)

    v = groove - np.sum(groove * normal, axis=-1, keepdims=True) * normal
    v /= np.maximum(1e-15, np.linalg.norm(v, axis=-1, keepdims=True))
    u = np.cross(v, normal)
    u /= np.maximum(1e-15, np.linalg.norm(u, axis=-1, keepdims=True))

    def transverse_s(ray_k):
        proj = v - np.sum(v * ray_k, axis=-1, keepdims=True) * ray_k
        norm = np.linalg.norm(proj, axis=-1, keepdims=True)
        fallback = np.cross(normal, ray_k)
        fallback_norm = np.linalg.norm(fallback, axis=-1, keepdims=True)
        axis = np.eye(3)[np.argmin(np.abs(ray_k), axis=-1)]
        fallback = np.where(fallback_norm > 1e-12, fallback, np.cross(ray_k, axis))
        chosen = np.where(norm > 1e-12, proj, fallback)
        return chosen / np.maximum(1e-15, np.linalg.norm(chosen, axis=-1, keepdims=True))

    s_in = transverse_s(incident)
    p_in = np.cross(incident, s_in)
    s_out = transverse_s(outgoing)
    p_out = np.cross(s_out, outgoing) if mode == 'reflection' else np.cross(outgoing, s_out)

    e_s = np.sum(field * s_in, axis=-1, keepdims=True)
    e_p = np.sum(field * p_in, axis=-1, keepdims=True)
    if jones_sp is not None:
        j = np.asarray(jones_sp, dtype=np.complex128)
        j00 = j[..., 0, 0][..., None] if j.ndim > 2 else j[0, 0]
        j01 = j[..., 0, 1][..., None] if j.ndim > 2 else j[0, 1]
        j10 = j[..., 1, 0][..., None] if j.ndim > 2 else j[1, 0]
        j11 = j[..., 1, 1][..., None] if j.ndim > 2 else j[1, 1]
        out_s = j00 * e_s + j01 * e_p
        out_p = j10 * e_s + j11 * e_p
    else:
        c_s = coefficient(te_efficiency, te_phase_rad)
        c_p = coefficient(tm_efficiency, tm_phase_rad)
        out_s = c_s * e_s
        out_p = c_p * e_p

    if spatial_cycles is not None:
        cycles = np.remainder(np.asarray(spatial_cycles, dtype=float), 1.)
        spatial = np.exp(2j * np.pi * cycles)[..., None]
    elif spatial_phase_rad is not None:
        spatial = np.exp(1j * np.asarray(spatial_phase_rad, dtype=float))[..., None]
    else:
        displacement_mm = np.asarray(displacement_mm, dtype=float)
        disp_u = np.sum(displacement_mm * u, axis=-1)
        cycles = np.remainder(order * grooves_mm * disp_u, 1.)
        spatial = np.exp(2j * np.pi * cycles)[..., None]
    return spatial * (out_s * s_out + out_p * p_out)


def coefficient(power_fraction, phase_rad):
    return math.sqrt(power_fraction) * complex(math.cos(phase_rad), math.sin(phase_rad))


def splitter_coefficients(params, ident):
    """A symmetric splitter illuminated from either side must be passive."""
    reflection = coefficient(params['reflectance'], params['reflection_phase_rad'])
    transmission = coefficient(params['transmittance'], params['transmission_phase_rad'])
    if max(abs(transmission + reflection)**2, abs(transmission - reflection)**2) > 1 + 1e-12:
        raise ValueError(ident + ': the declared symmetric splitter coefficients are not passive')
    return reflection, transmission


def snapshot(field, reason=None):
    if field is None:
        return dict(field=None, field_unavailable_reason=reason)
    return dict(field=dict(re=field.real.tolist(), im=field.imag.tolist()))


def _pixel_contrast(hits):
    """Branches of one launch share a phase origin. Independent launches add in power."""
    fields, pixels = {}, {}
    baseline = 0.
    for hit in hits:
        px = tuple(hit['pixel'])
        key = (px, hit.get('field_id'), hit['source_id'])
        state = hit['field']
        field = np.asarray(state['re'],float) + 1j*np.asarray(state['im'],float)
        baseline += float(power(field))
        fields[key] = fields.get(key,0.) + field
    for (px, _, _), field in fields.items():
        pixels[px] = pixels.get(px,0.) + float(power(field))
    low, high = min(pixels.values()), max(pixels.values())
    defined = len(pixels)>=2 and high>0
    return dict(samples=len(hits), illuminated_pixels=len(pixels),
                coherent_total_power=sum(pixels.values()), incoherent_total_power=baseline,
                peak_pixel_intensity=high, minimum_pixel_intensity=low,
                fringe_visibility=(high-low)/(high+low) if defined else None,
                visibility_scope='sampled Michelson contrast over detector pixels with arrivals',
                coherence_scope='sum vector fields within each launch and pixel; sum independent launch powers')


def detector_contrasts(hits, detector_frames=None):
    groups = {}
    for hit in hits:
        if hit.get('field') is not None:
            key = (hit['detector_id'],float(hit['wavelength_nm']))
            groups.setdefault(key,[]).append(hit)
    frames = detector_frames or {}
    out = []
    for (detector, wave), items in sorted(groups.items()):
        row = dict(detector_id=detector, wavelength_nm=wave, **_pixel_contrast(items))
        row['polarization'] = summarize_hits_polarization(items, detector_frame=frames.get(detector))
        out.append(row)
    return out
