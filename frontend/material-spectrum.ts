import type { OpticalModel, JsonValue } from './model-types.js';
const referenceKeys = new Set(['medium_id', 'medium_before', 'medium_after', 'medium_before_id', 'medium_after_id']);
/** Count physical references, including disabled elements that can be enabled later. */
export function materialReferences(model: OpticalModel, activeOnly = false): Record<string, number> {
    const counts = Object.fromEntries(Object.keys(model.media).map(id => [id, 0]));
    const visit = (value: JsonValue): void => {
        if (Array.isArray(value)) {
            value.forEach(visit);
            return;
        }
        if (!value || typeof value !== 'object')
            return;
        for (const [key, v] of Object.entries(value)) {
            if (referenceKeys.has(key) && typeof v === 'string' && v in counts)
                counts[v]++;
            else if (v && typeof v === 'object')
                visit(v);
        }
    };
    visit(model.environment);
    model.elements.filter(e => !activeOnly || e.enabled).forEach(e => visit(e.parameters));
    return counts;
}
export function spectralDomain(model: OpticalModel): [number, number] | null {
    const references = materialReferences(model, true);
    const tables = Object.entries(model.media)
        .filter(([id, medium]) => references[id] && medium.model === 'tabulated' && medium.samples?.length)
        .map(([,medium]) => medium.samples!);
    if (!tables.length) return null;
    return [Math.max(...tables.map(t => t[0].wavelength_nm)), Math.min(...tables.map(t => t[t.length - 1].wavelength_nm))];
}
export function checkWavelength(wave: number, domain: [number, number] | null): void {
    if (wave < 100 || wave > 10000 || !Number.isFinite(wave)) throw Error('波长必须在 100 至 10000 nm 之间。');
    if (domain && (wave < domain[0] - 1e-10 || wave > domain[1] + 1e-10))
        throw Error(`当前材料数据覆盖 ${domain[0]} 至 ${domain[1]} nm。请先在材料库补充该波长的折射率。`);
}
export function nextWavelength(waves: number[], domain: [number, number] | null): number | null {
    if (!domain) {
        const next = Math.max(...waves) + 1;
        if (next <= 10000) return next;
    }
    const [lo, hi] = domain || [100, 10000];
    const values = [...new Set([lo, ...waves.filter(w => w >= lo && w <= hi), hi])].sort((a,b) => a-b);
    let result: number | null = null, width = 0;
    for (let i = 1; i < values.length; i++) {
        const gap = values[i] - values[i-1];
        if (gap <= width || gap < 1e-9) continue;
        result = (values[i] + values[i-1]) / 2;
        width = gap;
    }
    return result ?? ([lo, hi].find(w => !waves.includes(w)) ?? null);
}

/** Spectral extent of the requested source in nm, including its nominal reference. */
export function sourceWavelengths(model: OpticalModel): number[] {
    const s = model.illumination, nominal = Number(s.lambda_nm);
    if (Array.isArray(s.wavelengths_nm)) {
        const weights = Array.isArray(s.wavelength_weights) ? s.wavelength_weights : null;
        return [nominal, ...s.wavelengths_nm.filter((_,i) => !weights || Number(weights[i]) > 0).map(Number)];
    }
    const span = Number(s.span_pm) / 1000, fwhm = Number(s.spectrum_fwhm_pm) / 1000;
    if (!(span > 0 && fwhm > 0 && Number(s.wavelength_count) > 1)) return [nominal];
    return [nominal, ...Array.from({length:Number(s.wavelength_count)}, (_, i) =>
        span * (2*i/(Number(s.wavelength_count)-1)-1)).filter(delta =>
            Math.exp(-4*Math.LN2*(delta/fwhm)**2) > 0).map(delta => nominal+delta)];
}
