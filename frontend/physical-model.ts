import { spectralDomain, checkWavelength, sourceWavelengths } from './material-spectrum.js';
/** One physical document. Both workspaces edit these exact element objects. */
import catalog from '../python_backend/src/ope_optics/scene_catalog.json' with { type: 'json' };
import contract from '../python_backend/src/ope_optics/model_contract.json' with { type: 'json' };
import { protocol } from './execution.js';
import type { OpticalModel, PhysicalElement, JsonObject, JsonValue, Medium } from './model-types.js';
export type { OpticalModel, PhysicalElement, JsonObject, JsonValue };
export const physicalContract = contract;
export const unitScale = contract.conversions;
export function isReceivedPath(path: OpticalPath): boolean { return path.events.some(e => e.interaction === contract.receipt.interaction && e.accepted) || contract.receipt.terminal_states.includes(path.termination); }
export const elementCatalog = catalog.types;
export const elementOptions = { interface: '光学界面', ...Object.fromEntries(catalog.types.map(t => [t.type, t.name])) };
export const modes = { sequential: '顺序', nonsequential: '非序列' } as const;
export type Mode = keyof typeof modes;
export interface Selection {
    elementId: string;
    surfaceId: string | null;
}
export interface SurfaceRow {
    id: string;
    element_id: string;
    name: string;
    face: string;
    interaction: string;
    position_mm: number[];
    rotation_deg: number[];
    normal: number[];
    geometry?: JsonObject;
    aperture?: JsonObject;
}
export interface DisplayMesh {
    positions_mm?: number[][];
    rings?: number;
    segments?: number;
    triangles_mm?: number[][];
    outlines_mm?: number[][][];
    sections_mm?: Record<string, number[][]>;
}
export interface DisplayStage {
    id: string;
    componentId: string;
    name: string;
    face?: string;
    type: string;
    f: {
        p: number[];
        u: number[];
        v: number[];
        n: number[];
    };
    w: number;
    h: number;
    mesh: DisplayMesh;
}
/** Recording planes have no glass volume and do not set the default lens scale. */
export function isReferenceStage(stage: DisplayStage): boolean { return stage.type === 'detector' || stage.type === 'reference'; }
export interface DisplayBody {
    id: string;
    front_id: string;
    back_id: string;
    triangles_mm: number[][];
    outlines_mm?: number[][][];
    medium_id?: string;
    material_name?: string;
    display_only?: boolean;
    boundary_definition?: string;
}
export interface DisplayComponent {
    id: string;
    name: string;
    type: string;
    position: number[];
    rotation: number[];
    stageIds: string[];
}
export interface RaySegment {
    a_mm: number[];
    b_mm: number[];
    kind: string;
}
export interface OpticalPath {
    id: string;
    source_id: number;
    field_id: string;
    wavelength_nm: number;
    weight: number;
    input_weight: number;
    position_mm: number[];
    direction: number[];
    valid: boolean;
    termination: string;
    opl_available: boolean;
    opl_mm: number | null;
    segments: RaySegment[];
    events: Array<{
        surface_id: string;
        element_id: string;
        position_mm: number[];
        direction_in: number[];
        direction_out: number[];
        index_before: number;
        index_after: number;
        accepted: boolean;
        interaction: string;
        opl_mm?: number;
    }>;
}
export interface OpticalHit {
    detector_id: string;
    ray_id: string;
    source_id: number;
    field_id: string;
    wavelength_nm: number;
    position_mm: number[];
    direction: number[];
    weight: number;
    u_mm: number;
    v_mm: number;
    pixel: number[];
    opl_mm?: number | null;
    field?: { re: number[]; im: number[] } | null;
    field_unavailable_reason?: string;
}
export interface DetectorStatistics {
    geometric_received_power_w?: number;
    id: string;
    name: string;
    count: number;
    weight: number;
    centroid_mm: number[] | null;
    rms_radius_mm: number | null;
    max_radius_mm: number | null;
    pixels: Array<{
        pixel: number[];
        weight: number;
    }>;
}
export interface Route {
    id: string;
    label: string;
    detector_id: string;
    count: number;
    weight: number;
    sequence: Array<{
        surface_id: string;
        interaction: string;
    }>;
}
export interface OpticalTrace {
    schema: 'ope-optical-trace-v1';
    model: OpticalModel;
    mode: Mode;
    paths: OpticalPath[];
    source_diagnostics?: {angular: string; angle_sample_count: number; angular_mean_mrad: number[]; angular_sigma_mrad: number[]; angular_truncated_fraction?: number; power_w?: number | null};
    interference?: Array<{
        detector_id: string;
        wavelength_nm: number;
        coherent_total_power: number;
        incoherent_total_power: number;
        interference_received_power_w?: number;
        illuminated_pixels: number;
        fringe_visibility: number | null;
        spatial_coherence?: 'independent' | 'coherent' | 'field_trace' | 'auto';
        channel_operators?: Array<{ field_id: string; route: string; operator: string; power: number }>;
        pixel_power?: number[][];
        valid_pixels?: boolean[][];
    }>;
    path_count: number;
    hits: OpticalHit[];
    detectors: DetectorStatistics[];
    routes: Route[];
    warnings: string[];
    counts: Record<string, number>;
    budget: Record<string, number>;
    weight_convention: string;
    execution: import('./execution.js').ExecutionRecord;
}
export interface DisplayFrame {
    model: {
        source: number[];
        stages: DisplayStage[];
        components: DisplayComponent[];
        bodies: DisplayBody[];
    };
    rays: OpticalPath[];
    field_ids: string[];
    wavelength_range_nm: number[];
}
export interface ModelDescription {
    schema: 'ope-optical-description-v1';
    model: OpticalModel;
    frame: DisplayFrame;
    surfaces: SurfaceRow[];
    spectrum: Array<{
        wavelength_nm: number;
        weight: number;
    }>;
    medium_indices: Record<string, number | null>;
    medium_spectra?: Record<string, { wavelength_nm: number; index: number }[]>;
}
export const clone = <T>(value: T): T => JSON.parse(JSON.stringify(value)) as T;
export function blankModel(): OpticalModel {
    const detector = newElement('interface', 'detector');
    object(detector.parameters.interaction).kind = 'detector';
    return { schema: 'ope-optical-model-v1', id: 'optical-model', name: '光学模型', mode: 'nonsequential', units: clone(contract.units) as OpticalModel['units'], environment: { medium_id: 'ambient' }, media: { ambient: { name: '环境介质', model: 'constant', index: 1 } }, illumination: { ...clone(catalog.source_defaults), fields: [{ id: 'field_0', offset_mm: [0, 0, 0], tilt_deg: [0, 0], weight: 1 }] }, elements: [detector], tracing: clone(catalog.trace_defaults), analysis: {}, metadata: {} };
}
export function object(value: JsonValue | undefined): JsonObject {
    if (!value || typeof value !== 'object' || Array.isArray(value))
        throw Error('需要参数对象');
    return value;
}
export function vector(value: JsonValue | undefined): number[] {
    if (!Array.isArray(value) || value.some(x => typeof x !== 'number' || !Number.isFinite(x)))
        throw Error('需要数值数组');
    return value as number[];
}
export const number = (value: JsonValue | undefined, fallback = 0): number => typeof value === 'number' ? value : fallback;
export function validateModel(model: unknown): asserts model is OpticalModel {
    protocol().validate(model, 'OpticalModel');
    const physical = model as OpticalModel;
    const domain = spectralDomain(physical);
    if (domain) sourceWavelengths(physical).forEach(w => checkWavelength(w, domain));
    JSON.stringify(model, (_, v) => {
        if (typeof v === 'number' && !Number.isFinite(v))
            throw Error('不能保存非有限数字');
        return v;
    });
}
export function nameOfType(type: string): string { return type === 'interface' ? '光学界面' : catalog.types.find(t => t.type === type)?.name || type; }
export function labelOf(key: string): string {
    const known = (contract.labels as Record<string, string>)[key];
    if (known)
        return known;
    const coefficient = /^a(\d+)(?:_([12]))?$/.exec(key);
    if (coefficient)
        return `A${coefficient[1]} / mm^${1 - Number(coefficient[1])}`;
    if (/^conic[12]$/.test(key))
        return '圆锥系数 K';
    if (/^radius[12]_mm$/.test(key))
        return '曲率半径 R / mm';
    return key;
}
export function newElement(type: string, id: string, z = contract.defaults.element_position_mm[2]): PhysicalElement {
    const position = clone(contract.defaults.element_position_mm);
    position[2] = z;
    if (type === 'interface')
        return { id, name: '光学界面', type, enabled: true, position_mm: position, rotation_deg: clone(contract.defaults.element_rotation_deg), parameters: clone(contract.defaults.interface) };
    const def = catalog.types.find(t => t.type === type);
    if (!def)
        throw Error('未知器件类型');
    const parameters = clone(def.defaults) as unknown as JsonObject;
    if (['lens', 'plate', 'prism'].includes(type)) {
        delete parameters.material;
        delete parameters.index;
        parameters.medium_id = 'glass_default';
    }
    return { id, name: def.name, type, enabled: true, position_mm: position, rotation_deg: clone(contract.defaults.element_rotation_deg), parameters };
}
export function insertElement(model: OpticalModel, type: string, id: string, z?: number): PhysicalElement {
    const element = newElement(type, id, z);
    if (element.parameters.medium_id === 'glass_default' && !model.media.glass_default)
        model.media.glass_default = clone(contract.defaults.glass_medium) as Medium;
    model.elements.push(element);
    return element;
}
export function modelIdentity(model: OpticalModel): string { return protocol().key(model); }
export function geometryIdentity(model: OpticalModel): string { return protocol().key({ units: model.units, elements: model.elements, media: model.media, environment: model.environment, position: model.illumination.position, rotation: model.illumination.rotation }); }
export function elementFor(model: OpticalModel, selection: Selection | null): PhysicalElement | undefined { return model.elements.find(e => e.id === selection?.elementId); }
export function changedElementType(element: PhysicalElement, type: string): PhysicalElement {
    const next = newElement(type, element.id);
    next.name = element.name;
    next.enabled = element.enabled;
    next.position_mm = clone(element.position_mm);
    next.rotation_deg = clone(element.rotation_deg);
    for (const key of Object.keys(next.parameters))
        if (key in element.parameters && typeof next.parameters[key] === typeof element.parameters[key])
            next.parameters[key] = clone(element.parameters[key]);
    return next;
}
export function getPath(target: unknown, path: string[]): JsonValue | undefined {
    let at = target;
    for (const key of path) {
        if (!at || typeof at !== 'object')
            return undefined;
        at = (at as Record<string, unknown>)[key];
    }
    return at as JsonValue | undefined;
}
export function setPath(target: unknown, path: string[], value: JsonValue): void {
    if (path.some(k => ['__proto__', 'constructor', 'prototype'].includes(k)))
        throw Error('非法参数路径');
    let at = target as Record<string, unknown>;
    for (const key of path.slice(0, -1)) {
        const next = at[key];
        if (!next || typeof next !== 'object')
            throw Error('参数路径不存在');
        at = next as Record<string, unknown>;
    }
    at[path[path.length - 1]] = value;
}
