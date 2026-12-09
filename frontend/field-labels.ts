/** User field coordinates and the shared physical launch-frame convention. */
import { object, vector, type OpticalModel, type JsonObject, type JsonValue } from './physical-model.js';
import { format } from './ui-elements.js';
export function fieldType(model: OpticalModel): string {
    return String(model.illumination.field_type || (model.illumination.kind === 'point' ? 'object_height' : 'angle'));
}
export function fieldAngles(field: JsonObject): number[] {
    const [rx, ry] = vector(field.tilt_deg || [0, 0]).map(v => v * Math.PI / 180);
    const rz = Number(field.roll_deg || 0) * Math.PI / 180;
    const x = Math.sin(ry) * Math.cos(rx), y = -Math.sin(rx), z = Math.cos(ry) * Math.cos(rx);
    return [Math.atan2(Math.cos(rz) * x - Math.sin(rz) * y, z), Math.atan2(Math.sin(rz) * x + Math.cos(rz) * y, z)].map(v => v * 180 / Math.PI);
}
export function setFieldAngle(field: JsonObject, axis: number, value: number): void {
    const angles = fieldAngles(field);
    angles[axis] = value;
    const [tx, ty] = angles.map(v => Math.tan(v * Math.PI / 180));
    field.tilt_deg = [-Math.atan2(ty, Math.sqrt(1 + tx * tx)) * 180 / Math.PI, angles[0]];
    field.roll_deg = 0;
}
export function fieldLabel(model: OpticalModel, id: string): string {
    const fields = Array.isArray(model.illumination.fields) ? model.illumination.fields : [];
    const f = fields.map(v => object(v)).find(f => f.id === id);
    if (!f)
        return id;
    const name = typeof f.name === 'string' ? f.name.trim() : '';
    if (fieldType(model) === 'angle') {
        const [x, y] = fieldAngles(f);
        const coordinates = !x && !y ? '轴上 · 0°' : `视场角 (${format(x)}, ${format(y)})°`;
        const coordinateName = /^(轴上(?:\s|$)|方向角\s*\(|视场角\s*\(|[XY]\s*[+-]?[0-9.]+\s*°)/i;
        return name && !coordinateName.test(name) ? `${name} · ${coordinates}` : coordinates;
    }
    const p = vector(model.illumination.position), d = vector(f.offset_mm || [0, 0, 0]);
    const x = p[0] + d[0], y = p[1] + d[1];
    const coordinates = !x && !y ? '轴上物点 · 0 mm' : !x ? `物高 Y=${format(y)} mm` : `物点 (${format(x)}, ${format(y)}) mm`;
    return name && !/^(轴上|物点|物高|field[_ ]?\d+$|[XY]\s*=)/i.test(name) ? name+' · '+coordinates : coordinates;
}
export function changeFieldType(model: OpticalModel, type: string): void {
    model.illumination.field_type = type;
    const angular = type === 'angle';
    model.illumination.kind = angular ? 'finite' : 'point';
    model.illumination.sampling = angular ? 'grid' : 'hexapolar';
    if (!angular) delete model.illumination.extended;
    if (angular) {
        model.illumination.divergence_x_mrad = 0;
        model.illumination.divergence_y_mrad = 0;
    }
    for (const value of model.illumination.fields as JsonValue[]) {
        const f = object(value);
        f.offset_mm = [0, 0, 0];
        f.tilt_deg = [0, 0];
        f.roll_deg = 0;
        delete f.wavelength_offsets;
        if (angular && model.analysis.stop_id) f.pupil_aiming = 'stop';
        else f.pupil_aiming = 'manual';
    }
}
