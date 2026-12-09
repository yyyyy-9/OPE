"""Material laws shared by prescription, solid-scene and exchange adapters."""
from bisect import bisect_left
from math import isfinite

from .materials import index as catalog_index


def sampled_law(samples):
    if not isinstance(samples, list) or not samples:
        raise ValueError('A tabulated medium needs wavelength/index samples')
    previous = 0.
    for point in samples:
        if not isinstance(point, dict) or any(type(point.get(k)) not in (float,int) for k in ('wavelength_nm','index')):
            raise ValueError('Each material sample needs numeric wavelength_nm and index')
        wave, value = point['wavelength_nm'], point['index']
        if not (isfinite(wave) and wave > previous and isfinite(value) and 0 < value <= 4):
            raise ValueError('Material wavelengths must increase and refractive indices must be in (0, 4]')
        previous = wave
    return {'model': 'tabulated', 'samples': samples}


def material_law(medium):
    if medium['model'] == 'tabulated':
        return sampled_law(medium.get('samples'))
    if medium['model'] == 'birefringent':
        from .anisotropic_grin import validate_birefringent_medium
        return validate_birefringent_medium(medium)
    if medium['model'] == 'grin':
        from .anisotropic_grin import validate_grin_medium
        return validate_grin_medium(medium)
    if 'samples' in medium:
        raise ValueError('Material samples require model=tabulated')
    return medium['model']


def refractive_index(law, wavelength_nm, custom=None):
    if not isinstance(law, dict):
        return catalog_index('custom' if law == 'constant' else law, wavelength_nm, custom)
    m_type = law.get('model')
    if m_type == 'birefringent':
        from .anisotropic_grin import birefringent_indices
        return birefringent_indices(law, wavelength_nm)[0]
    if m_type == 'grin':
        from .anisotropic_grin import grin_base_index
        return grin_base_index(law, wavelength_nm)
    if m_type != 'tabulated' or not isfinite(wavelength_nm) or wavelength_nm <= 0:
        raise ValueError('Expected a tabulated medium and a finite positive wavelength')
    samples = law['samples']
    idx = bisect_left(samples, wavelength_nm, key=lambda point: point['wavelength_nm'])
    for candidate in (idx, idx - 1):
        if 0 <= candidate < len(samples) and abs(samples[candidate]['wavelength_nm'] - wavelength_nm) <= 1e-10:
            return samples[candidate]['index']
    if not 0 < idx < len(samples):
        raise ValueError(f'{wavelength_nm:g} nm outside tabulated material range; no extrapolation')
    left, right = samples[idx - 1], samples[idx]
    fraction = (wavelength_nm - left['wavelength_nm']) / (right['wavelength_nm'] - left['wavelength_nm'])
    return left['index'] + fraction * (right['index'] - left['index'])


def scene_law(law):
    return 'custom' if law == 'constant' else law


def medium_from_law(law, nominal):
    return {**(law if isinstance(law, dict) else {'model': 'constant' if law == 'custom' else law}), 'index': nominal}


def validate_spectral_coverage(model):
    """Check every active source wavelength against its referenced material data."""
    from .illumination import spectral_samples
    source = model['illumination']
    waves = {source['lambda_nm'], *(w for w, _ in spectral_samples(source))}
    used = {model['environment']['medium_id']}
    for element in model['elements']:
        if element['enabled']:
            params = element['parameters']
            used.update(params[key] for key in ('medium_id','medium_before_id','medium_after_id') if key in params)
            action = params.get('interaction', {})
            used.update(action[key] for key in ('medium_before','medium_after') if key in action)
    for name in sorted(used):
        medium = model['media'][name]
        if medium['model'] == 'birefringent':
            from .anisotropic_grin import birefringent_indices
            law = material_law(medium)
            for wave in sorted(waves):
                birefringent_indices(law, wave)
            continue
        if medium['model'] == 'grin':
            law = material_law(medium)
            for wave in sorted(waves):
                refractive_index(law, wave)
            continue
        if medium['model'] != 'tabulated':
            continue
        law = material_law(medium)
        for wave in sorted(waves):
            try:
                refractive_index(law,wave)
            except ValueError as error:
                lo, hi = law['samples'][0]['wavelength_nm'], law['samples'][-1]['wavelength_nm']
                raise ValueError(f"{name}: {wave:g} nm outside tabulated material range [{lo:g}, {hi:g}] nm. "
                                 "Add a measured refractive index first (先在材料库补充该波长的折射率).") from error
