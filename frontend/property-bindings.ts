/** Shared parameter bindings for prescription cells, inspectors and commands. */
import { physicalContract, object, vector, number, getPath, setPath, labelOf, elementCatalog, type OpticalModel, type PhysicalElement, type JsonValue, type SurfaceRow } from './physical-model.js';
import { newElement, clone, elementOptions } from './physical-model.js';
import { invalidateRoute } from './model-edits.js';
export interface PropertyBinding {
    key: string;
    label: string;
    path: string[];
    type: 'number' | 'text' | 'boolean' | 'select' | 'array';
    choices?: Record<string, string>;
    readOnly?: boolean;
}
const bind = (key: string, label: string, path: string[], type: PropertyBinding['type'] = 'number', choices?: Record<string, string>): PropertyBinding => ({ key, label, path, type, choices });
const interactionChoices = physicalContract.interactions;
const opticsSide = (row: SurfaceRow): string => row.face === 'back' ? '2' : '1';
type SurfacePreset = {
    name: string;
    interaction: string;
    geometry: string;
    grating_mode?: string;
};
const presets: Record<string, SurfacePreset> = physicalContract.surface_presets;
export const surfaceTypeOptions = { ...Object.fromEntries(Object.entries(presets).map(([k, p]) => [k, p.name])), ...Object.fromEntries(Object.entries(elementOptions).filter(([k]) => !['interface', 'mirror', 'grating', 'detector', 'stop', 'block'].includes(k)).map(([k, v]) => ['element:' + k, v])) };
export function surfaceOptionsFor(element: PhysicalElement): Record<string, string> {
    return Object.fromEntries(Object.entries(surfaceTypeOptions).filter(([key]) => {
        if (!key.includes('cylinder_') && !key.endsWith('_zernike') && !key.endsWith('_grid_sag')) return true;
        if (element.type === 'interface') return true;
        return ['lens', 'mirror'].includes(element.type) && key.startsWith(element.type === 'lens' ? 'refract_' : 'mirror_');
    }));
}
export function surfaceType(element: PhysicalElement, row: SurfaceRow, model?: OpticalModel): string {
    const kind = element.type === 'interface' ? String(object(element.parameters.interaction).kind) : element.type === 'lens' ? 'refract' : element.type;
    if (kind === 'refract' || kind === 'mirror')
        return kind + '_' + geometryKind(element, row, model);
    if (kind === 'grating')
        return (element.type === 'interface' ? object(element.parameters.interaction).grating_mode : element.parameters.grating_mode) === 'transmission' ? 'transmission_grating' : 'reflection_grating';
    return kind in presets ? kind : 'element:' + element.type;
}
export function surfaceTypeLabel(element: PhysicalElement, row: SurfaceRow, model?: OpticalModel): string { return surfaceTypeOptions[surfaceType(element, row, model)] || String(element.type); }
export function changesWholeElement(element: PhysicalElement, value: string): boolean {
    if (value.startsWith('element:'))
        return element.type !== value.slice(8);
    const preset = presets[value];
    if (!preset)
        return false;
    return element.type !== 'interface' && !((element.type === 'lens' && preset.interaction === 'refract') || (element.type === preset.interaction));
}
export function changeSurfaceType(model: OpticalModel, row: SurfaceRow, value: string): void {
    let element = model.elements.find(e => e.id === row.element_id);
    if (!element)
        throw Error('表面不存在');
    if (value.startsWith('element:'))
        throw Error('实体类别修改由器件转换入口处理');
    const preset = presets[value];
    if (!preset)
        throw Error('未知表面类型');
    const oldAction = element.type === 'interface' ? object(element.parameters.interaction) : element.parameters;
    const oldKind = element.type === 'interface' ? oldAction.kind : element.type === 'lens' ? 'refract' : element.type;
    if (oldKind !== preset.interaction || preset.grating_mode && oldAction.grating_mode !== preset.grating_mode)
        invalidateRoute(model);
    if (element.type === 'lens' && preset.interaction === 'refract' || element.type === 'mirror' && preset.interaction === 'mirror') {
        changeGeometry(model, row, preset.geometry);
        return;
    }
    if (element.type === 'grating' && preset.interaction === 'grating') {
        element.parameters.grating_mode = preset.grating_mode || 'reflection';
        element.parameters.medium_before_id ??= model.environment.medium_id;
        element.parameters.medium_after_id ??= model.environment.medium_id;
        element.parameters.transmittance ??= physicalContract.defaults.interface.interaction.diffraction_efficiency;
        return;
    }
    if (element.type === preset.interaction && element.type !== 'interface')
        return;
    if (element.type !== 'interface') {
        const old = element, r = readRadius(old, row);
        element = newElement('interface', old.id);
        Object.assign(element, { name: old.name, enabled: old.enabled, position_mm: clone(old.position_mm), rotation_deg: clone(old.rotation_deg) });
        const ap = object(element.parameters.aperture);
        ap.width_mm = number(old.parameters.diameter_mm, number(old.parameters.width_mm, physicalContract.defaults.interface.aperture.width_mm));
        ap.height_mm = number(old.parameters.diameter_mm, number(old.parameters.height_mm, physicalContract.defaults.interface.aperture.height_mm));
        ap.shape = typeof old.parameters.shape === 'string' ? old.parameters.shape : ap.width_mm === ap.height_mm ? 'circle' : 'rectangle';
        object(element.parameters.geometry).radius_mm = r || 0;
        model.elements[model.elements.indexOf(old)] = element;
    }
    const action = object(element.parameters.interaction);
    action.kind = preset.interaction;
    if (preset.grating_mode) {
        action.grating_mode = preset.grating_mode;
        for (const key of ['grooves_mm', 'order', 'groove_angle_deg', 'diffraction_efficiency'] as const)
            action[key] ??= physicalContract.defaults.interface.interaction[key];
    }
    if (!['refract', 'grating'].includes(preset.interaction) || preset.interaction === 'grating' && preset.grating_mode === 'reflection')
        action.medium_after = action.medium_before;
    if (preset.interaction === 'phase' && vector(action.phase_coeff_nm || []).length !== physicalContract.phase_modes.length)
        action.phase_coeff_nm = physicalContract.phase_modes.map(() => 0);
    changeGeometry(model, { ...row, element_id: element.id }, preset.geometry);
}
export function geometryChoices(element: PhysicalElement): Record<string, string> {
    if (element.type === 'interface' && !['refract', 'mirror'].includes(String(object(element.parameters.interaction).kind)))
        return { plane: physicalContract.geometry_labels.plane };
    return ['lens', 'mirror', 'interface'].includes(element.type) ? { ...physicalContract.geometry_labels, cylinder_u: physicalContract.enums.profile.cylinder_u, cylinder_v: physicalContract.enums.profile.cylinder_v, zernike: physicalContract.enums.profile.zernike, grid_sag: physicalContract.enums.profile.grid_sag } : { ...physicalContract.geometry_labels };
}
const reflectionPhase = 'reflection_phase_rad';
const transmissionPhase = 'transmission_phase_rad';
const gratingCoherentKeys = new Set(['coherent_grating', 'te_efficiency', 'tm_efficiency', 'te_phase_rad', 'tm_phase_rad']);
export function isReflectionGrating(element: PhysicalElement | undefined): boolean {
    if (!element)
        return false;
    if (element.type === 'grating')
        return element.parameters.grating_mode !== 'transmission';
    if (element.type === 'interface') {
        const act = object(element.parameters.interaction);
        return act.kind === 'grating' && act.grating_mode !== 'transmission';
    }
    return false;
}
export function readBinding(element: PhysicalElement, binding: PropertyBinding): JsonValue | undefined {
    const value = getPath(element, binding.path);
    if (value === undefined && (binding.key === reflectionPhase || binding.key === transmissionPhase)) {
        const response = elementCatalog.find(entry => entry.type === (element.type === 'interface' ? 'mirror' : element.type));
        return response?.defaults[binding.key];
    }
    if (value === undefined && gratingCoherentKeys.has(binding.key)) {
        if (binding.key === 'coherent_grating')
            return false;
        if (binding.key === 'te_efficiency' || binding.key === 'tm_efficiency')
            return element.type === 'interface' ? number(object(element.parameters.interaction).diffraction_efficiency, 1) : 1;
        const mode = element.type === 'interface' ? object(element.parameters.interaction).grating_mode : element.parameters.grating_mode;
        return mode === 'transmission' ? 0 : Math.PI;
    }
    return value;
}
export function writeBinding(model: OpticalModel, id: string, binding: PropertyBinding, value: JsonValue): void {
    const element = model.elements.find(e => e.id === id);
    if (!element)
        throw Error('器件已不存在');
    if (binding.readOnly)
        throw Error('该值由器件几何生成');
    const previous = readBinding(element, binding);
    setPath(element, binding.path, value);
    if (element.type === 'interface') {
        const p = element.parameters, ap = object(p.aperture), action = object(p.interaction), g = object(p.geometry);
        if (binding.key === 'width' && ['circle', 'annular'].includes(String(ap.shape)))
            ap.height_mm = ap.width_mm;
        if (binding.key === 'interaction') {
            invalidateRoute(model);
            if (action.kind !== 'refract')
                action.medium_after = action.medium_before;
            if (action.kind === 'phase' && vector(action.phase_coeff_nm).length !== physicalContract.phase_modes.length)
                action.phase_coeff_nm = physicalContract.phase_modes.map(() => 0);
            if (!['refract', 'mirror'].includes(String(action.kind))) {
                g.radius_mm = 0;
                g.conic = 0;
                g.asphere = [];
            }
        }
        if (binding.key === 'coherent_grating' && value) {
            const eff = number(action.diffraction_efficiency, 1);
            const phase = action.grating_mode === 'transmission' ? 0 : Math.PI;
            action.te_efficiency ??= eff;
            action.tm_efficiency ??= eff;
            action.te_phase_rad ??= phase;
            action.tm_phase_rad ??= phase;
        }
        if (binding.key === 'medium_after' && previous !== value) {
            // In an explicit ordered prescription the material after this face
            // is the incident material of the following space, not another edit.
            const following = model.elements.slice(model.elements.indexOf(element) + 1).filter(e => e.enabled);
            for (const next of following) {
                if (next.type !== 'interface')
                    break;
                const n = object(next.parameters.interaction);
                if (n.medium_before !== previous)
                    break;
                n.medium_before = value;
                if (n.medium_after === previous)
                    n.medium_after = value;
                else
                    break;
            }
        }
    }
}
export function readRadius(element: PhysicalElement, row: SurfaceRow): number | null {
    if (element.type === 'interface')
        return number(object(element.parameters.geometry).radius_mm);
    if (element.type === 'lens')
        return number(element.parameters['radius' + opticsSide(row) + '_mm']);
    if (element.type === 'mirror')
        return number(element.parameters.radius_mm);
    return null;
}
export function radiusBinding(element: PhysicalElement, row: SurfaceRow): PropertyBinding | null {
    if (element.type === 'interface')
        return ['refract', 'mirror'].includes(String(object(element.parameters.interaction).kind)) ? bind('radius', 'R / mm', ['parameters', 'geometry', 'radius_mm']) : null;
    if (element.type === 'lens')
        return bind('radius', 'R / mm', ['parameters', 'radius' + opticsSide(row) + '_mm']);
    if (element.type === 'mirror')
        return bind('radius', 'R / mm', ['parameters', 'radius_mm']);
    return null;
}
export function geometryKind(element: PhysicalElement, row: SurfaceRow, model?: OpticalModel): string {
    const inferred = inferredGeometry(element, row);
    // A zero-coefficient asphere and a zero-curvature sphere need an editor
    // family choice. Persist that choice with history; numerical geometry is
    // still defined exclusively by the coefficients, never by this hint.
    const hint = object(object(model?.metadata.editor || {}).surface_forms || {})[element.id + ':' + row.face];
    if (hint === 'asphere' && ['plane', 'sphere'].includes(inferred)) return 'asphere';
    if (hint === 'sphere' && inferred === 'plane') return 'sphere';
    return inferred;
}
function inferredGeometry(element: PhysicalElement, row: SurfaceRow): string {
    const p = element.parameters;
    if (p.profile === 'cylinder_u' || p.profile === 'cylinder_v' || p.profile === 'zernike' || p.profile === 'grid_sag')
        return String(p.profile);
    if (element.type === 'interface') {
        const g = object(p.geometry);
        if (g.profile === 'cylinder_u' || g.profile === 'cylinder_v' || g.profile === 'zernike' || g.profile === 'grid_sag')
            return String(g.profile);
        if (Array.isArray(g.zernike_coeff_mm) && g.zernike_coeff_mm.length > 0)
            return 'zernike';
        if (g.grid_sag && typeof g.grid_sag === 'object')
            return 'grid_sag';
        return vector(g.asphere).length || number(g.conic) !== 0 ? 'asphere' : number(g.radius_mm) !== 0 ? 'sphere' : 'plane';
    }
    if (element.type === 'lens' || element.type === 'mirror') {
        const suffix = element.type === 'lens' ? '_' + opticsSide(row) : '';
        const conic = number(p['conic' + (element.type === 'lens' ? opticsSide(row) : '')]);
        return conic !== 0 || [4, 6, 8, 10].some(n => number(p['a' + n + suffix]) !== 0) ? 'asphere' : readRadius(element, row) ? 'sphere' : 'plane';
    }
    return 'plane';
}
export function changeGeometry(model: OpticalModel, row: SurfaceRow, kind: string): void {
    const element = model.elements.find(e => e.id === row.element_id);
    if (!element)
        throw Error('器件不存在');
    const p = element.parameters;
    if (element.type === 'interface') {
        const g = object(p.geometry);
        if (!['plane', 'sphere', 'asphere', 'cylinder_u', 'cylinder_v', 'zernike', 'grid_sag'].includes(kind))
            throw Error('该显式界面不支持此面型');
        g.profile = (kind.startsWith('cylinder_') || kind === 'zernike' || kind === 'grid_sag') ? kind : 'conic';
        if (kind === 'plane') {
            g.radius_mm = 0;
            g.conic = 0;
            g.asphere = [];
        }
        else if (kind === 'sphere' || kind.startsWith('cylinder_')) {
            g.asphere = [];
            g.conic = 0;
        }
        else if (kind === 'zernike') {
            if (!Array.isArray(g.zernike_coeff_mm) || !g.zernike_coeff_mm.length)
                g.zernike_coeff_mm = Array(9).fill(0);
            g.zernike_indexing ??= 'fringe';
        }
        else if (kind === 'grid_sag') {
            g.grid_sag ??= { nx: 5, ny: 5, dx_mm: 5, dy_mm: 5, z_mm: Array(25).fill(0) };
        }
        else if (!vector(g.asphere).length)
            g.asphere = [0, 0, 0, 0];
    }
    else if (['lens', 'mirror'].includes(element.type)) {
        p.profile = (kind.startsWith('cylinder_') || kind === 'zernike' || kind === 'grid_sag') ? kind : 'sphere';
        const side = element.type === 'lens' ? opticsSide(row) : '', suffix = side ? '_' + side : '';
        if (kind === 'plane') {
            const r = radiusBinding(element, row);
            if (r)
                setPath(element, r.path, 0);
        }
        if (kind !== 'asphere') {
            p['conic' + side] = 0;
            for (const n of [4, 6, 8, 10])
                p['a' + n + suffix] = 0;
        }
    }
    const editor = model.metadata.editor = object(model.metadata.editor || {});
    const forms = editor.surface_forms = object(editor.surface_forms || {});
    forms[element.id + ':' + row.face] = kind;
}
export function opticalBindings(element: PhysicalElement, row: SurfaceRow, model: OpticalModel): PropertyBinding[] {
    const p = element.parameters;
    const media = Object.fromEntries(Object.entries(model.media).map(([id, m]) => [id, m.name]));
    if (element.type === 'interface')
        return [bind('interaction', '光学作用', ['parameters', 'interaction', 'kind'], 'select', interactionChoices), bind('medium_before', '面前介质', ['parameters', 'interaction', 'medium_before'], 'select', media), bind('medium_after', '面后介质', ['parameters', 'interaction', 'medium_after'], 'select', media)];
    if (['lens', 'plate', 'prism'].includes(element.type))
        return [bind('medium_id', '玻璃介质', ['parameters', 'medium_id'], 'select', media)];
    if (element.type === 'grating' && p.grating_mode === 'transmission')
        return [bind('medium_before_id', '入射侧材料', ['parameters', 'medium_before_id'], 'select', media), bind('medium_after_id', '透射侧材料', ['parameters', 'medium_after_id'], 'select', media)];
    if (element.type === 'mirror')
        return [bind('reflectance', '功率反射率', ['parameters', 'reflectance'])];
    return [];
}
export function apertureBindings(element: PhysicalElement): PropertyBinding[] {
    if (element.type === 'interface')
        return [bind('width', '孔径宽 / mm', ['parameters', 'aperture', 'width_mm']), bind('height', '孔径高 / mm', ['parameters', 'aperture', 'height_mm']), bind('shape', '孔径形状', ['parameters', 'aperture', 'shape'], 'select', physicalContract.enums.shape)];
    const p = element.parameters;
    return ['diameter_mm', 'width_mm', 'height_mm'].filter(key => key in p).map(key => bind(key, (physicalContract.labels as Record<string, string>)[key], ['parameters', key]));
}
export function extendedBindings(element: PhysicalElement, row: SurfaceRow, model?: OpticalModel): PropertyBinding[] {
    const p = element.parameters;
    if (element.type === 'interface') {
        const action = object(p.interaction);
        const geometry = object(p.geometry);
        const kind = geometryKind(element, row, model);
        const virt = (action.kind === 'refract' || action.kind === 'mirror' || action.virtual_propagation !== undefined) ? [bind('virtual_propagation', labelOf('virtual_propagation'), ['parameters', 'interaction', 'virtual_propagation'], 'boolean')] : [];
        const response = action.kind === 'mirror' ? [bind(reflectionPhase, labelOf(reflectionPhase), ['parameters', 'interaction', reflectionPhase])] : [];
        if (action.kind === 'grating') {
            const coherentFields = action.coherent_grating ? (['te_efficiency', 'tm_efficiency', 'te_phase_rad', 'tm_phase_rad'] as const).map(k => bind(k, labelOf(k), ['parameters', 'interaction', k])) : [];
            return [...(action.grating_mode === 'transmission' && model ? opticalBindings(element, row, model).filter(b => b.key === 'medium_before') : []), bind('grooves_mm', '刻线 / mm⁻¹', ['parameters', 'interaction', 'grooves_mm']), bind('order', '衍射级次 m', ['parameters', 'interaction', 'order']), bind('groove_angle_deg', '槽向 / °', ['parameters', 'interaction', 'groove_angle_deg']), bind('diffraction_efficiency', '所选级次功率比例', ['parameters', 'interaction', 'diffraction_efficiency']), bind('coherent_grating', labelOf('coherent_grating'), ['parameters', 'interaction', 'coherent_grating'], 'boolean'), ...coherentFields];
        }
        if (action.kind === 'phase')
            return [bind('phase_radius_mm', '归一半径 / mm', ['parameters', 'interaction', 'phase_radius_mm']), ...physicalContract.phase_modes.map((name, i) => bind('phase_' + i, `${name} / nm`, ['parameters', 'interaction', 'phase_coeff_nm', String(i)]))];
        if (kind === 'asphere')
            return [...response, ...virt, bind('conic', 'K', ['parameters', 'geometry', 'conic']), ...vector(geometry.asphere).map((_, i) => bind('a' + (4 + 2 * i), `A${4 + 2 * i} / mm^${-3 - 2 * i}`, ['parameters', 'geometry', 'asphere', String(i)]))];
        if (kind === 'zernike')
            return [...response, ...virt, bind('conic', 'K', ['parameters', 'geometry', 'conic']), bind('zernike_radius_mm', 'Zernike归一半径 / mm', ['parameters', 'geometry', 'zernike_radius_mm']), ...vector(geometry.zernike_coeff_mm || []).map((_, i) => bind('z_' + (i + 1), `Z${i + 1} / mm`, ['parameters', 'geometry', 'zernike_coeff_mm', String(i)]))];
        if (action.kind === 'detector')
            return [...virt, bind('pixels_x', 'u 像元数', ['parameters', 'detector', 'pixels_x']), bind('pixels_y', 'v 像元数', ['parameters', 'detector', 'pixels_y'])];
        return [...response, ...virt];
    }
    const phaseKeys = element.type === 'splitter' ? [reflectionPhase, transmissionPhase] : element.type === 'mirror' ? [reflectionPhase] : [];
    const response = phaseKeys.map(key => bind(key, labelOf(key), ['parameters', key]));
    if (element.type === 'lens' || element.type === 'mirror') {
        const wedge = element.type === 'lens' && row.face === 'back' ? [bind('wedge_x_deg', labelOf('wedge_x_deg'), ['parameters', 'wedge_x_deg']), bind('wedge_y_deg', labelOf('wedge_y_deg'), ['parameters', 'wedge_y_deg'])] : [];
        if (geometryKind(element, row, model) !== 'asphere')
            return [...response, ...wedge];
        const side = element.type === 'lens' ? opticsSide(row) : '', suffix = side ? '_' + side : '';
        return [...response, ...wedge, bind('conic', 'K', ['parameters', 'conic' + side]), ...[4, 6, 8, 10].map(n => bind('a' + n, `A${n} / mm^${1 - n}`, ['parameters', 'a' + n + suffix]))];
    }
    if (element.type === 'jones') {
        const jChoices: Record<string, string> = {
            bypass: '透射旁路',
            polarizer: '理想线偏振片',
            waveplate: '理想波片',
            rotator: '旋光器',
            absorb: '吸收遮挡',
            custom: '自定义 2×2 Jones',
        };
        const jKind = String(p.kind || 'bypass');
        const rows: PropertyBinding[] = [
            bind('shape', '孔径形状', ['parameters', 'shape'], 'select', { rectangle: '矩形', circle: '圆形' }),
            bind('kind', 'Jones 算子类型', ['parameters', 'kind'], 'select', jChoices),
        ];
        if (jKind === 'polarizer')
            rows.push(bind('axis_deg', '透光轴角 / °', ['parameters', 'axis_deg']));
        if (jKind === 'waveplate')
            rows.push(bind('fast_axis_deg', '快轴角 / °', ['parameters', 'fast_axis_deg']), bind('retardance_waves', '相位延迟 / λ', ['parameters', 'retardance_waves']));
        if (jKind === 'rotator')
            rows.push(bind('angle_deg', '旋光角 / °', ['parameters', 'angle_deg']));
        if (jKind !== 'absorb')
            rows.push(bind('transmittance', labelOf('transmittance'), ['parameters', 'transmittance']), bind('phase_rad', '附加相位 / rad', ['parameters', 'phase_rad']));
        return rows;
    }
    const excluded = new Set(['width_mm', 'height_mm', 'diameter_mm', 'material', 'index', 'medium_id', 'medium_before_id', 'medium_after_id', 'grating_mode', ...phaseKeys, ...(element.type === 'grating' ? [p.grating_mode === 'transmission' ? 'reflectance' : 'transmittance', ...(p.coherent_grating ? [] : ['te_efficiency', 'tm_efficiency', 'te_phase_rad', 'tm_phase_rad', 'phase_origin_rad'])] : [])]);
    const extra = element.type === 'grating' && p.grating_mode === 'transmission' && model ? opticalBindings(element, row, model).filter(b => b.key === 'medium_before_id') : [];
    const customLabels: Record<string, string> = { phase_origin_rad: '刻线相位原点 / rad' };
    return [...response, ...extra, ...Object.entries(p).filter(([key, value]) => !excluded.has(key) && ['number', 'boolean', 'string'].includes(typeof value)).map(([key, value]) => {
            const choices = (physicalContract.enums as Record<string, Record<string, string>>)[key];
            return bind(key, customLabels[key] || (physicalContract.labels as Record<string, string>)[key] || key, ['parameters', key], choices ? 'select' : typeof value === 'boolean' ? 'boolean' : typeof value === 'number' ? 'number' : 'text', choices);
        })];
}
export function addAsphereTerm(model: OpticalModel, row: SurfaceRow): void {
    const element = model.elements.find(e => e.id === row.element_id);
    if (!element || element.type !== 'interface')
        throw Error('此实体元件支持 A4–A10；可变阶数请使用显式光学界面');
    const coeff = vector(object(element.parameters.geometry).asphere);
    coeff.push(0);
}
export function changeInterval(model: OpticalModel, rows: SurfaceRow[], surfaceId: string, nextValue: number): void {
    const at = rows.findIndex(r => r.id === surfaceId);
    const current = rows[at], next = rows[at + 1];
    if (!current || !next)
        throw Error('最后一面没有后续间隔');
    const element = model.elements.find(e => e.id === current.element_id)!;
    const index = model.elements.indexOf(element);
    // Editor convention: signed projection on the selected face normal. It is
    // independent of tracing mode and is never interpreted as optical path.
    const normal = current.normal;
    const old = next.position_mm.reduce((v, p, i) => v + (p - current.position_mm[i]) * normal[i], 0), delta = nextValue - old;
    if (current.element_id === next.element_id) {
        if (!('thickness_mm' in element.parameters))
            throw Error('此元件的面间关系由其几何参数定义');
        element.parameters.thickness_mm = number(element.parameters.thickness_mm) + delta;
    }
    for (let i = index + 1; i < model.elements.length; i++)
        model.elements[i].position_mm = model.elements[i].position_mm.map((p, j) => p + delta * normal[j]);
}
