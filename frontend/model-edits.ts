/** Document edits shared by tables, commands and navigation; no ray physics here. */
import { clone, object, changedElementType, insertElement, physicalContract, type OpticalModel, type PhysicalElement } from './physical-model.js';
import type { OpticalProject } from './model-types.js';

export function cloneProjectModel(project: OpticalProject): OpticalModel {
    const source = project.models.find(m => m.id === project.active_model_id) || project.models[0];
    let n = project.models.length + 1;
    let newId = `${source.id}_v${n}`;
    while (project.models.some(m => m.id === newId)) {
        n++;
        newId = `${source.id}_v${n}`;
    }
    const copy = clone(source);
    copy.id = newId;
    copy.name = `${source.name} · 方案 ${n}`;
    project.models.push(copy);
    project.active_model_id = copy.id;
    return copy;
}
export function removeProjectModel(project: OpticalProject, id = project.active_model_id): void {
    if (project.models.length < 2)
        throw Error('工程至少保留一个模型方案');
    const at = project.models.findIndex(m => m.id === id);
    if (at < 0)
        return;
    project.models.splice(at, 1);
    if (project.active_model_id === id)
        project.active_model_id = project.models[Math.min(at, project.models.length - 1)].id;
}

export function invalidateRoute(model: OpticalModel): void { delete model.tracing.sequence; }
export function addElement(model: OpticalModel, type: string, id: string, selectedId?: string): PhysicalElement {
    const selected = model.elements.find(e => e.id === selectedId);
    const before = selected && (selected.type === 'detector' || selected.type === 'interface' && object(selected.parameters.interaction).kind === 'detector');
    const added = insertElement(model, type, id, (selected?.position_mm[2] || 0) + (before ? -20 : 20));
    if (selected) {
        model.elements.pop();
        model.elements.splice(model.elements.indexOf(selected) + (before ? 0 : 1), 0, added);
    }
    invalidateRoute(model);
    return added;
}
export function reorderElement(model: OpticalModel, id: string, delta: number): void {
    const i = model.elements.findIndex(e => e.id === id), j = i + delta;
    if (i < 0 || j < 0 || j >= model.elements.length) return;
    [model.elements[i], model.elements[j]] = [model.elements[j], model.elements[i]];
    invalidateRoute(model);
}
export function removeElement(model: OpticalModel, id: string): void {
    const i = model.elements.findIndex(e => e.id === id);
    if (i < 0) return;
    if (model.elements.length === 1 && !model.wave) throw Error('至少保留一个光学器件');
    model.elements.splice(i, 1);
    invalidateRoute(model);
    const forms = object(object(model.metadata.editor || {}).surface_forms || {});
    for (const key of Object.keys(forms)) if (key === id || key.startsWith(id + ':')) delete forms[key];
}
export function duplicateElement(model: OpticalModel, id: string, newId: string): PhysicalElement {
    const i = model.elements.findIndex(e => e.id === id);
    if (i < 0) throw Error('器件不存在');
    const added = clone(model.elements[i]);
    added.id = newId;
    added.name += ' 副本';
    added.position_mm[2] += 10;
    model.elements.splice(i + 1, 0, added);
    const forms = object(object(model.metadata.editor || {}).surface_forms || {});
    for (const [key, value] of Object.entries(forms)) if (key.startsWith(id + ':')) forms[newId + key.slice(id.length)] = clone(value);
    invalidateRoute(model);
    return added;
}
export function replaceElementType(model: OpticalModel, id: string, type: string): void {
    const i = model.elements.findIndex(e => e.id === id);
    if (i < 0) throw Error('器件不存在');
    model.elements[i] = changedElementType(model.elements[i], type);
    const forms = object(object(model.metadata.editor || {}).surface_forms || {});
    for (const key of Object.keys(forms)) if (key.startsWith(id + ':')) delete forms[key];
    if (model.elements[i].parameters.medium_id === 'glass_default' && !model.media.glass_default)
        model.media.glass_default = clone(physicalContract.defaults.glass_medium) as OpticalModel['media'][string];
    invalidateRoute(model);
}
