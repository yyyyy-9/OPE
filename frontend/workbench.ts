/** Application orchestration. Physics, editing, rendering and jobs have separate owners. */
import { api } from './client.js';
import { DocumentStore, type OpticalProject, type ProjectDraft, type DocumentChange } from './document-store.js';
import { readProject } from './project-loader.js';
import { installPaneLayout } from './pane-layout.js';
import { DocumentFiles } from './document-files.js';
import { GeometryStore } from './geometry-store.js';
import { addElement, reorderElement, removeElement, duplicateElement, replaceElementType, invalidateRoute, cloneProjectModel, removeProjectModel } from './model-edits.js';
import { SelectionStore } from './selection-store.js';
import { ResultStore, type ComputedResult } from './result-store.js';
import { TaskStore } from './task-store.js';
import { Layout2D } from './layout2d.js';
import { Layout3D } from './layout3d.js';
import { PrescriptionView, type PrescriptionActions } from './prescription-view.js';
import { SettingsView } from './settings-view.js';
import { renderMaterials } from './material-editor.js';
import { fieldLabel } from './field-labels.js';
import { AnalysisView, sequentialAnalyses, nonsequentialAnalyses, type AnalysisData } from './analysis-view.js';
import { CommandController, commandHelp } from './commands.js';
import { applyTheme, theme, categoryColor } from './theme.js';
import { download, svgBlob, imageBlob, copyImage } from './file-io.js';
import { node, button, format } from './ui-elements.js';
import { keepEditing, initialProjection } from './view-state.js';
import { protocol, type Operation } from './execution.js';
import { clone, object, vector, number, blankModel, physicalContract, elementCatalog, modelIdentity, geometryIdentity, newElement, isReceivedPath, type OpticalModel, type SurfaceRow, type OpticalTrace, type ModelDescription, type JsonValue, type Mode } from './physical-model.js';
import { writeBinding, radiusBinding, opticalBindings, apertureBindings, extendedBindings, changeGeometry, addAsphereTerm, changeInterval, changeSurfaceType, changesWholeElement, isReflectionGrating, type PropertyBinding } from './property-bindings.js';
import type { PerformanceResult } from './analysis-types.js';
import type { ScanResult, ScalarResult, InverseResult } from './contracts.js';
const el = <T extends HTMLElement = HTMLElement>(id: string): T => {
    const e = document.getElementById(id);
    if (!e)
        throw Error('Missing control ' + id);
    return e as T;
};
const input = (id: string) => el<HTMLInputElement>(id), choice = (id: string) => el<HTMLSelectElement>(id), dialog = (id: string) => el<HTMLDialogElement>(id);
interface Runtime {
    backend_version: string;
    physical_contract_sha256: string;
    python_version: string;
    runtime_id: string;
    build_id: string;
    torch: {
        available: boolean;
        version?: string;
    };
    [key: string]: unknown;
}
let store: DocumentStore | null = null, description: ModelDescription | null = null, descriptionKey = '', geometryTimer = 0, fitNext = true, activeView = '2d', connected = false;
let runtime: Runtime | null = null, pendingDraft: ProjectDraft | null = null;
let replacing = false;
let geometryFailed = false;
let fitFirstPaths = true;
const selection = new SelectionStore(), results = new ResultStore();
const tasks = new TaskStore((text, p) => status(p?.total ? `${text} ${p.completed || 0}/${p.total}` : p?.evaluations ? `优化评估 ${p.evaluations} · ${format(p.loss_nm2)} nm²` : text));
const fetchGeometry = (document: OpticalModel, signal?: AbortSignal) => api<ModelDescription>('geometry', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ document }), signal });
const geometry = new GeometryStore(fetchGeometry);
const files = new DocumentFiles(() => store, status, (model, active) => active ? geometry.request(model) : fetchGeometry(model));
applyTheme();
const view2 = new Layout2D(el('layout-2d'));
let view3: Layout3D | null = null;
const current = (): OpticalModel => {
    if (!store)
        throw Error('模型尚未载入');
    return store.model;
};
function status(text: string): void { el('status').textContent = text; }
function log(text: string, bad = false): void {
    const out = el('console-output');
    out.append(node('div', 'console-line' + (bad ? ' error' : ''), text));
    while (out.children.length > 180)
        out.firstChild?.remove();
    out.scrollTop = out.scrollHeight;
}
function error(text = ''): void {
    el('error').textContent = text;
    el('error').hidden = !text;
    if (text)
        log(text, true);
}
function safe<T extends unknown[]>(fn: (...args: T) => void | Promise<void>): (...args: T) => void {
    return (...args) => {
        try {
            Promise.resolve(fn(...args)).catch(e => error((e as Error).message));
        }
        catch (e) {
            error((e as Error).message);
        }
    };
}
function edit(label: string, fn: (m: OpticalModel) => void): void {
    if (!store)
        return;
    error();
    if (store.transaction(label, fn)) {
        log(label);
        status('模型已修改；旧结果已失效');
    }
}
function selectedRow(): SurfaceRow {
    const row = description?.surfaces.find(r => r.id === selection.selected?.surfaceId) || description?.surfaces.find(r => r.element_id === selection.selected?.elementId);
    if (!row)
        throw Error('先选择一个表面');
    return row;
}
function property(row: SurfaceRow, binding: PropertyBinding, value: JsonValue): void {
    if (binding.key === 'interaction' && !['refract', 'mirror'].includes(String(value))) {
        const e = current().elements.find(e => e.id === row.element_id)!;
        const g = object(e.parameters.geometry);
        if ((number(g.radius_mm) !== 0 || vector(g.asphere).some(v => v !== 0)) && !confirm('此作用目前要求平面，将清除当前曲率和非球面项。可撤销。继续？'))
            return;
    }
    edit('修改 ' + row.id + ' · ' + binding.label, m => writeBinding(m, row.element_id, binding, value));
}
const actions: PrescriptionActions = {
    select: (row, reveal = true) => {
        selection.surface(row.id, description?.surfaces || [], reveal);
    }, hover: ids => selection.hover(ids), property: safe(property),
    surfaceType: safe((row, value) => {
        if (value.startsWith('element:')) {
            actions.type(row, value.slice(8));
            return;
        }
        const element = current().elements.find(e => e.id === row.element_id)!;
        if (changesWholeElement(element, value) && !confirm('此操作会将整个器件转换为独立表面，保留位置与姿态，双面实体及不兼容参数会被替换。可撤销。继续？'))
            return;
        const preset = (physicalContract.surface_presets as Record<string, {
            geometry: string;
        }>)[value];
        if (preset?.geometry === 'plane' && element.type === 'interface') {
            const geometry = object(element.parameters.geometry);
            if ((number(geometry.radius_mm) !== 0 || vector(geometry.asphere).some(v => v !== 0)) && !confirm('所选类型使用平面，将清除曲率和非球面项。可撤销。继续？'))
                return;
        }
        edit('表面类型', m => changeSurfaceType(m, row, value));
    }),
    rotation: (id, axis, value) => edit('全局姿态', m => m.elements.find(e => e.id === id)!.rotation_deg[axis] = value),
    geometry: safe((row, kind) => {
        const e = current().elements.find(e => e.id === row.element_id)!;
        if (kind !== 'asphere' && e.type === 'interface' && vector(object(e.parameters.geometry).asphere).some(v => v !== 0) && !confirm('切换面型将清除非球面系数。可撤销。继续？'))
            return;
        edit('修改面型', m => changeGeometry(m, row, kind));
        renderEditors();
    }),
    type: safe((row, type) => {
        if (type === current().elements.find(e => e.id === row.element_id)?.type)
            return;
        if (!confirm('更改器件类别会保留位置、姿态及兼容参数；其他参数采用类别默认值。可撤销。继续？'))
            return;
        edit('更改器件类别', m => replaceElementType(m, row.element_id, type));
    }),
    name: (id, name) => edit('名称', m => m.elements.find(e => e.id === id)!.name = name), enabled: (id, on) => edit('启用器件', m => { m.elements.find(e => e.id === id)!.enabled = on; invalidateRoute(m); }),
    interval: safe(async (row, v) => {
        if (descriptionKey !== geometryIdentity(current())) await refreshGeometry();
        if (descriptionKey !== geometryIdentity(current())) throw Error('几何正在更新，请稍后编辑面间隔');
        edit('有符号间隔', m => changeInterval(m, description!.surfaces, row.id, v));
    }), pose: (id, axis, v) => edit('全局坐标', m => m.elements.find(e => e.id === id)!.position_mm[axis] = v)
};
const table = new PrescriptionView(el('prescription-table'), actions);
const settings = new SettingsView(el('settings-body'), el('element-tree'), { edit, locate: (row, extensions) => {
        dock('prescription');
        table.select({ elementId: row.element_id, surfaceId: row.id }, true);
        if (extensions)
            table.locateExtensions();
    }, materials: () => showMaterials(), select: (elementId, surfaceId) => { selection.choose({ elementId, surfaceId }); }, property: actions.property, geometry: actions.geometry, type: actions.type, add: () => dialog('add-dialog').showModal(), remove: () => remove(), duplicate: () => duplicate(), coefficient: () => edit('增加偶次系数', m => addAsphereTerm(m, selectedRow())), littrow: safe(async () => { status(await littrowAlign()); }) });
const analysis = new AnalysisView(el('analysis-content'), el('analysis-options'), { edit, run: op => void run(op), route: index => {
        const r = data().trace?.routes[index];
        if (r)
            edit('选择真实路径', m => { m.tracing.sequence = clone(r.sequence) as unknown as JsonValue; m.mode = 'sequential'; });
    }, applyPhase: () => applyPhase() });
function data(): AnalysisData {
    const m = current(), get = <T extends ComputedResult>(op: Operation): T | null => {
        try {
            return results.get<T>(op, m, analysis.options(m, op));
        }
        catch {
            return null;
        }
    };
    return { trace: get<OpticalTrace>('trace'), performance: get<PerformanceResult>('performance'), scan: get<ScanResult>('scan'), wave: get<ScalarResult>('wave'), compensation: get<InverseResult & ComputedResult>('compensate') };
}
function activeResult(): ComputedResult | null {
    if (!store)
        return null;
    const d = data(), op = analysis.operation();
    return (op === 'performance' ? d.performance : op === 'scan' ? d.scan : op === 'wave' ? d.wave : op === 'compensate' ? d.compensation : d.trace) as ComputedResult | null;
}
function chrome(): void {
    if (!store)
        return;
    input('model-name').value = current().name;
    choice('mode').value = current().mode;
    el('dirty').textContent = store.dirty ? '●' : '';
    el<HTMLButtonElement>('undo').disabled = !store.canUndo;
    el<HTMLButtonElement>('redo').disabled = !store.canRedo;
    const models = choice('model-select');
    models.replaceChildren(...store.project.models.map(m => new Option(m.name, m.id)));
    models.value = current().id;
    models.hidden = store.project.models.length < 2;
    el('delete-model').hidden = store.project.models.length < 2;
    const selectedElement = current().elements.find(e => e.id === selection.selected?.elementId);
    el<HTMLButtonElement>('duplicate-element').disabled = !selectedElement;
    el('littrow-align').hidden = !isReflectionGrating(selectedElement);
    el<HTMLButtonElement>('trace').disabled = tasks.busy || !connected;
    el<HTMLButtonElement>('cancel').disabled = !tasks.busy;
    el<HTMLButtonElement>('calculate').textContent = analysis.operation() === 'compensate' ? '优化' : analysis.operation() === 'scan' ? '扫描' : '计算';
    el('calculate').hidden = analysis.operation() === 'trace';
    const compMethod = analysis.options(current(), 'compensate').method;
    const needsTorch = analysis.operation() === 'compensate' && (compMethod === 'torch-lbfgs' || compMethod === 'scipy-lbfgs');
    el<HTMLButtonElement>('calculate').disabled = tasks.busy || !connected || (needsTorch && !runtime?.torch.available);
    for (const id of ['export-result', 'export-csv'])
        el<HTMLButtonElement>(id).disabled = !activeResult();
    for (const id of ['export-analysis', 'copy-analysis'])
        el<HTMLButtonElement>(id).disabled = !analysis.lastSvg;
}
function renderEditors(): void {
    if (!store)
        return;
    keepEditing([el('settings-body'), el('prescription-table')], () => {
        settings.render(current(), description, selection.selected);
        el('prescription-table').dataset.context = current().id;
        table.geometryReady = !geometryFailed;
        table.render(current(), description?.surfaces || []);
    });
    el<HTMLTextAreaElement>('model-json').value = JSON.stringify(current(), null, 2);
    if (dialog('materials-dialog').open)
        refreshMaterials();
}
function renderAnalyses(): void {
    if (!store)
        return;
    const m = current(), detectors = analysis.reconcileDetectors(m), d = data();
    analysis.actuatorSurfaces = (description?.surfaces || []).map(r => ({id:r.id, label:r.name+' · '+r.id, kind:r.interaction}));
    analysis.stopOptions = Object.fromEntries((description?.surfaces || []).filter(r => ['refract', 'stop', 'aperture', 'mirror', 'phase'].includes(r.interaction)).map(r => [r.id, r.name + ' · ' + r.id]));
    keepEditing([el('analysis-options')], () => { el('analysis-options').dataset.context = m.id + ':' + analysis.operation(); analysis.set(m, d); });
    analysis.bindFigures();
    choice('analysis-kind').replaceChildren(...Object.entries(m.mode === 'sequential' ? sequentialAnalyses : nonsequentialAnalyses).map(([id, label]) => new Option(label, id)));
    choice('analysis-kind').value = analysis.kind;
    const fs = choice('analysis-field');
    fs.replaceChildren(new Option('全部视场', 'all'), ...((m.illumination.fields as JsonValue[]) || []).map(f => new Option(fieldLabel(m, String(object(f).id)), String(object(f).id))));
    fs.value = analysis.fieldId;
    fs.hidden = ['detector', 'pixels', 'amplitudes', 'paths', 'power', 'scan', 'wave', 'compensation'].includes(analysis.kind);
    const selector = choice('detector');
    selector.replaceChildren(...detectors.map(d => new Option(d.name, d.id)));
    selector.value = analysis.detectorId;
    selector.hidden = !['detector', 'pixels', 'amplitudes', 'scan'].includes(analysis.kind);
    choice('mtf-model').hidden = !['mtf', 'defocus'].includes(analysis.kind);
    chrome();
}
function attachPaths(): void {
    if (!description || !store)
        return;
    const trace = data().trace, paths = trace?.paths || [], by = choice('ray-color-by').value, palette = choice('ray-colormap').value, lost = input('show-lost').checked;
    view2.setPaths(paths, by, palette, lost);
    view3?.setPaths(paths, by, palette, lost);
    if (trace && fitFirstPaths) {
        view2.fit();
        view3?.fit();
        fitFirstPaths = false;
    }
    const ids = description.frame.field_ids, legend = el('layout-legend');
    legend.replaceChildren();
    if (by === 'field')
        ids.forEach((id, i) => { const n = node('span', 'legend-item', fieldLabel(current(), id)); n.style.setProperty('--series-color', categoryColor(i, ids.length, palette)); legend.append(n); });
    else {
        const ls = description.spectrum.map(p => p.wavelength_nm);
        legend.textContent = ls.length ? `${format(Math.min(...ls))} → ${format(Math.max(...ls))} nm` : '';
    }
    const shown = lost ? paths.length : paths.filter(isReceivedPath).length;
    el('layout-summary').textContent = trace ? `${trace.path_count} 路径 · 显示 ${shown}${lost ? '' : ' 条接收路径'}` : `${current().elements.length} 器件 · ${description.surfaces.length} 面`;
    if (trace) {
        const note = node('span', 'legend-note', lost ? '淡线：未接收样本（被截光或逃逸）' : '仅显示实际接收路径');
        note.title = `照明截面 ${current().illumination.width_mm} × ${current().illumination.height_mm} mm；显示为代表抽样，命中与功率统计使用全部追迹结果。`;
        legend.append(note);
    }
}
function selectionChanged(reveal: boolean): void {
    const s = selection.selected;
    table.select(s, reveal);
    settings.highlight(s, reveal);
    view2.highlight(s, selection.hovered);
    view3?.highlight(s, selection.hovered);
    const r = description?.surfaces.find(r => r.id === s?.surfaceId);
    el('selection-label').textContent = r ? `${r.id} · ${r.name}` : s?.elementId || '选择一个表面';
    el('surface-context').textContent = r ? `${r.id} · ${((physicalContract.interactions as Record<string, string>)[r.interaction] || r.interaction)}` : '';
    if (settings.tab === 'surface' && store)
        settings.render(current(), description, s);
    chrome();
}
selection.onChange = (_, reveal) => selectionChanged(reveal);
selection.onHover = ids => { table.highlight(ids); view2.highlight(selection.selected, ids); view3?.highlight(selection.selected, ids); };
function setSettings(tab: 'system' | 'surface'): void { settings.tab = tab; document.querySelectorAll<HTMLElement>('[data-settings]').forEach(b => b.classList.toggle('selected', b.dataset.settings === tab)); settings.render(current(), description, selection.selected); }
function picked(ids: string[], elementId: string | null): void {
    if (!description)
        return;
    if (ids.length) {
        selection.cycle(ids, description.surfaces);
    }
    else if (elementId) {
        selection.choose({ elementId, surfaceId: null });
    }
    const list = el('pick-list');
    list.replaceChildren();
    list.hidden = ids.length < 2;
    if (ids.length > 1) {
        list.append(node('small', 'muted', '重叠面 · 再次点击循环'));
        ids.forEach(id => list.append(button(id, () => selection.surface(id, description!.surfaces))));
    }
}
let lastScaleMmPerPx = 0;
function updateScaleBar(mmPerPx = lastScaleMmPerPx): void {
    lastScaleMmPerPx = mmPerPx;
    const bar = el('scale-bar');
    if (activeView !== '2d' || !(mmPerPx > 0) || !Number.isFinite(mmPerPx)) {
        bar.hidden = true;
        return;
    }
    const target = mmPerPx * 80, base = 10 ** Math.floor(Math.log10(target));
    const barMm = ([1, 2, 5, 10].find(v => v * base >= target) || 10) * base;
    const px = Math.max(24, Math.round(barMm / mmPerPx));
    const line = node('div', 'scale-bar-line');
    line.style.width = `${px}px`;
    bar.replaceChildren(line, node('span', '', `${format(barMm, 4)} mm`));
    bar.hidden = false;
}
view2.onSelect = picked;
view2.onHover = ids => selection.hover(ids);
view2.onCursor = text => { el('cursor-coords').textContent = activeView === '2d' ? text : ''; };
view2.onViewport = mmPerPx => updateScaleBar(mmPerPx);
function setView(view: string): void {
    activeView = view;
    el('layout-2d').hidden = view !== '2d';
    el('layout-3d').hidden = view !== '3d';
    el('view-2d').classList.toggle('selected', view === '2d');
    el('view-3d').classList.toggle('selected', view === '3d');
    choice('projection-plane').hidden = view !== '2d';
    if (view !== '2d')
        el('cursor-coords').textContent = '';
    updateScaleBar();
    el('interaction-hint').textContent = view === '2d' ? theme.interaction.twoDHint : theme.interaction.threeDHint;
    if (view === '3d' && !view3) {
        view3 = new Layout3D(el('layout-3d'));
        view3.onSelect = picked;
        view3.onHover = ids => selection.hover(ids);
        view3.setLabelMode(choice('label-mode').value as 'all' | 'active' | 'none');
        if (description)
            view3.setFrame(clone(description.frame), true);
    }
    view3?.resize();
    attachPaths();
    selectionChanged(false);
}
async function refreshGeometry(): Promise<void> {
    clearTimeout(geometryTimer);
    if (!store)
        return;
    const m = clone(current()), key = geometryIdentity(m), identity = modelIdentity(m);
    try {
        const desc = await geometry.request(m);
        if (!desc || identity !== modelIdentity(current()))
            return;
        description = desc;
        descriptionKey = key;
        geometryFailed = false;
        store.markValidated(identity);
        view2.setFrame(clone(desc.frame), fitNext);
        view3?.setFrame(clone(desc.frame), fitNext);
        fitNext = false;
        selection.reconcile(m.elements.map(e => e.id), desc.surfaces);
        renderEditors();
        renderAnalyses();
        attachPaths();
        selectionChanged(false);
        el('geometry-state').hidden = true;
        if (!tasks.busy) status('几何已更新；计算使用当前模型');
    }
    catch (e) {
        if (identity === modelIdentity(current())) {
            error((e as Error).message);
            geometryFailed = true;
            renderEditors();
            el('geometry-state').textContent = '当前参数未通过校验；图中保留上次几何';
            el('geometry-state').hidden = false;
            status('当前参数未通过几何校验；草稿已保留');
        }
    }
}
function changed(change?: DocumentChange): void {
    if (!store || replacing)
        return;
    if (change?.kind === 'saved') { chrome(); return; }
    tasks.invalidate();
    geometry.invalidate();
    geometryFailed = false;
    el('geometry-state').textContent = '更新几何…';
    el('geometry-state').hidden = descriptionKey === geometryIdentity(current());
    requestAnimationFrame(() => { renderEditors(); renderAnalyses(); attachPaths(); chrome(); });
    clearTimeout(geometryTimer);
    geometryTimer = window.setTimeout(() => void refreshGeometry(), descriptionKey !== geometryIdentity(current()) ? 180 : 0);
    if (store.storageWarning)
        error(store.storageWarning);
    chrome();
}
async function importDocument(raw: unknown): Promise<ModelDescription> { return api<ModelDescription>('model', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ document: raw }) }); }
function selectInitialProjection(): void {
    const m = current(), plane = initialProjection([vector(m.illumination.position), ...m.elements.filter(e => e.enabled).map(e => e.position_mm)]);
    choice('projection-plane').value = plane;
    view2.setPlane(plane);
}
async function load(raw: unknown, clean = false): Promise<boolean> {
    const project = await readProject(raw, importDocument);
    if (store && !await files.allowReplace()) return false;
    installProject(project, clean);
    await refreshGeometry();
    return true;
}
function installProject(project: OpticalProject, clean: boolean, draft?: ProjectDraft): void {
    replacing = true;
    try {
        error();
        if (!store) {
            store = new DocumentStore(project, localStorage);
            store.subscribe = changed;
        }
        else if (clean || draft) store.load(project, draft);
        else store.transaction('载入模型', (_, p) => { p.models = clone(project.models); p.name = project.name; p.active_model_id = project.active_model_id; });
        descriptionKey = '';
        description = null;
        fitNext = true;
        fitFirstPaths = true;
        files.reset();
        analysis.fieldId = 'all';
        analysis.kind = current().elements.length === 0 && current().wave ? 'wave' : current().mode === 'sequential' ? 'spot' : 'detector';
        analysis.detectorId = '';
        selection.selected = null;
        selectInitialProjection();
    } finally { replacing = false; }
    changed();
}
async function run(op: Operation = analysis.operation()): Promise<void> {
    if (!store)
        return;
    error();
    const m = clone(current()), options = analysis.options(m, op);
    status('提交 ' + op + '…');
    const pending = tasks.run(op, m, options);
    chrome();
    try {
        const r = await pending as ComputedResult | null;
        if (!r)
            return;
        results.put(op, m, options, r);
        store.markValidated(modelIdentity(m));
        renderAnalyses();
        attachPaths();
        status(`${op} 已完成 · ${format(r.execution.elapsed_s, 4)} s`);
        log(`${op} ${r.execution.request_sha256.slice(0, 12)} · ${format(r.execution.elapsed_s, 4)} s`);
    }
    finally {
        chrome();
    }
}
async function switchMode(mode: Mode): Promise<void> {
    if (!store || mode === current().mode)
        return;
    const source = clone(current()), id = modelIdentity(source);
    if (mode === 'sequential' && !source.elements.every(e => !e.enabled || e.type === 'interface') && !Array.isArray(source.tracing.sequence)) {
        status('从当前几何识别实际可达路线…');
        let trace = data().trace;
        if (!trace?.routes.length) {
            const m = clone(source);
            m.mode = 'nonsequential';
            const pending = tasks.run('trace', m, analysis.options(m, 'trace'));
            chrome();
            trace = await pending as OpticalTrace | null;
        }
        if (modelIdentity(current()) !== id)
            return;
        if (!trace?.routes.length)
            throw Error('未找到到达接收面的路径，先检查光源与器件。未替换任何几何。');
        const selected = trace.routes.find(r => r.detector_id === analysis.detectorId) || trace.routes[0];
        edit('切换顺序追迹', m => { m.mode = mode; m.tracing.sequence = clone(selected.sequence) as unknown as JsonValue; });
    }
    else
        edit('切换追迹调度', m => m.mode = mode);
    status('调度已切换；器件、光源和介质保持原值');
    chrome();
}
function add(type: string): void {
    const id = type + '_' + Date.now().toString(36);
    edit('增加 ' + type, m => addElement(m, type, id, selection.selected?.elementId));
    selection.choose({ elementId: id, surfaceId: null });
    dialog('add-dialog').close();
    setSettings('surface');
}
function reorder(delta: number): void {
    const id = selection.selected?.elementId;
    if (!id)
        return;
    edit('调整处方顺序', m => reorderElement(m, id, delta));
}
function remove(): void {
    const id = selection.selected?.elementId;
    if (!id)
        return;
    edit('删除器件', m => removeElement(m, id));
}
function duplicate(): void {
    const id = selection.selected?.elementId, e = current().elements.find(e => e.id === id);
    if (!e)
        return;
    const newId = e.type + '_' + Date.now().toString(36);
    edit('复制器件', m => duplicateElement(m, e.id, newId));
    selection.choose({ elementId: newId, surfaceId: null });
}
async function littrowAlign(): Promise<string> {
    const id = selection.selected?.elementId || description?.surfaces.find(s => s.id === selection.selected?.surfaceId)?.element_id;
    const e = current().elements.find(v => v.id === id);
    if (!isReflectionGrating(e))
        throw Error('请先选择一个反射光栅器件或反射光栅面');
    const solved = await api<{ rotation: number[]; littrow_angle_deg?: number }>('littrow', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ document: current(), component_id: e!.id }),
    });
    edit('Littrow 对准 · ' + e!.id, m => {
        m.elements.find(v => v.id === e!.id)!.rotation_deg = clone(solved.rotation);
        invalidateRoute(m);
    });
    return `Littrow 自准直已设置${solved.littrow_angle_deg !== undefined ? `（θ_L = ${format(solved.littrow_angle_deg, 5)}°）` : ''}：姿态 (${solved.rotation.map(v => format(v, 5)).join(', ')})°`;
}
function applyPhase(): void {
    const r = data().compensation;
    if (!r)
        return;
    const compModel = r.compensated_model as OpticalModel | null | undefined;
    if (compModel && Array.isArray(compModel.elements)) {
        const targetId = r.actuator?.surface_id || r.phase_surface?.id || '';
        const label = r.actuator?.mode === 'zernike_sag' ? '应用自由曲面波前补偿' : '应用公共相位补偿';
        edit(label, m => {
            m.elements = clone(compModel.elements);
            m.media = clone(compModel.media);
            if (compModel.analysis.stop_id) m.analysis.stop_id = compModel.analysis.stop_id;
            if (compModel.analysis.performance_options) m.analysis.performance_options = clone(compModel.analysis.performance_options);
            invalidateRoute(m);
        });
        if (targetId)
            selection.choose({ elementId: targetId, surfaceId: targetId });
        return;
    }
    if (!r.phase_surface || typeof r.phase_insert_index !== 'number')
        throw Error('当前补偿结果未提供可写回的模型或相位安装面');
    if (current().elements.some(e => e.type !== 'interface'))
        throw Error('应用相位安装面目前要求显式表面处方；未自动转换实体器件');
    const p = r.phase_surface, index = r.phase_insert_index;
    const target = current().elements.find(e => e.id === p.id);
    edit('应用公共相位补偿', m => {
        if (target)
            object(m.elements.find(e => e.id === target.id)!.parameters.interaction).phase_coeff_nm = clone(r.coeff_nm);
        else {
            const phase = newElement('interface', p.id);
            phase.name = '公共补偿相位面';
            phase.position_mm = clone(p.origin_mm);
            phase.rotation_deg = clone(p.rotation_deg || [0, 0, 0]);
            phase.parameters.aperture = clone(p.aperture) as unknown as JsonValue;
            const medium = index ? String(object(m.elements[index - 1].parameters.interaction).medium_after) : m.environment.medium_id;
            phase.parameters.interaction = { ...object(phase.parameters.interaction), kind: 'phase', medium_before: medium, medium_after: medium, phase_radius_mm: p.phase_radius_mm || 1, phase_coeff_nm: clone(r.coeff_nm) };
            m.elements.splice(index, 0, phase);
            invalidateRoute(m);
        }
    });
    selection.choose({ elementId: p.id, surfaceId: p.id });
}
async function save(as = false): Promise<void> {
    await files.save(as);
}
async function runtimeRefresh(): Promise<void> {
    try {
        const r = await api<Runtime>('runtime');
        if (r.physical_contract_sha256 !== await protocol().digest(physicalContract))
            throw Error('本机服务与当前工作台版本不匹配。请重新运行“启动光路.vbs”或“打开光路.cmd”，使用启动器打开的新地址。编辑草稿会保留。');
        if (runtime && (r.runtime_id !== runtime.runtime_id || r.build_id !== runtime.build_id)) {
            tasks.invalidate();
            results.clear();
        }
        runtime = r;
        connected = true;
        el('runtime-status').textContent = `Python ${r.python_version} · 内核 ${r.backend_version} · Torch ${r.torch.available ? '✓' : '缺失'}`;
        el('runtime-details').textContent = JSON.stringify(r, null, 2);
    }
    catch (e) {
        connected = false;
        el('runtime-status').textContent = '服务未连接';
        el('runtime-details').textContent = (e as Error).message;
        error((e as Error).message);
    }
    chrome();
}
function dock(tab: string): void {
    for (const name of ['prescription', 'console', 'document'])
        el(name + '-pane').hidden = name !== tab;
    document.querySelectorAll<HTMLElement>('[data-dock]').forEach(b => b.classList.toggle('selected', b.dataset.dock === tab));
}
const commands = new CommandController({ select: id => {
        const row = description?.surfaces.find(r => r.id === id);
        if (row)
            selection.surface(id, description!.surfaces);
        else if (current().elements.some(e => e.id === id))
            selection.choose({ elementId: id, surfaceId: null });
        else
            throw Error('没有找到 ' + id);
        setSettings('surface');
    }, set: (key, value) => {
        const row = selectedRow(), e = current().elements.find(e => e.id === row.element_id)!, aliases: Record<string, string> = { R: 'radius', K: 'conic', m: 'order', g: 'grooves_mm' }, name = aliases[key] || key.toLowerCase(), pose = /^(r?)([xyz])$/i.exec(key);
        if (pose) {
            const axis = 'xyz'.indexOf(pose[2].toLowerCase());
            edit('命令坐标 ' + key, m => m.elements.find(v => v.id === e.id)![pose[1] ? 'rotation_deg' : 'position_mm'][axis] = Number(value));
            return;
        }
        const bindings = [radiusBinding(e, row), ...opticalBindings(e, row, current()), ...apertureBindings(e), ...extendedBindings(e, row, current())].filter((b): b is PropertyBinding => !!b), b = bindings.find(b => b.key.toLowerCase() === name);
        if (!b)
            throw Error(`当前面没有参数 ${key}；可用参数：${['X', 'Y', 'Z', 'Rx', 'Ry', 'Rz', ...bindings.map(item => item.key)].join(', ')}`);
        property(row, b, value);
    }, mode: switchMode, run: async (kind) => {
        if (kind === 'trace') {
            await run('trace');
            return;
        }
        if (kind) {
            if (!(kind in (current().mode === 'sequential' ? sequentialAnalyses : nonsequentialAnalyses)))
                throw Error('当前工作模式不提供此分析类型');
            analysis.kind = kind;
            renderAnalyses();
        }
        await run();
    }, add, duplicate, remove, littrow: littrowAlign, hints: () => {
        const ids = Array.from(new Set([...(description?.surfaces.map(s => s.id) || []), ...(store ? current().elements.map(e => e.id) : [])]));
        let keys = ['X', 'Y', 'Z', 'Rx', 'Ry', 'Rz'];
        try {
            const row = selectedRow(), e = current().elements.find(v => v.id === row.element_id)!;
            const bindings = [radiusBinding(e, row), ...opticalBindings(e, row, current()), ...apertureBindings(e), ...extendedBindings(e, row, current())].filter((b): b is PropertyBinding => !!b);
            keys = ['R', 'K', ...bindings.map(b => b.key), ...keys];
        }
        catch { }
        const analyses = store ? Object.keys(current().mode === 'sequential' ? sequentialAnalyses : nonsequentialAnalyses) : [];
        const types = ['interface', ...elementCatalog.map(t => t.type)];
        return { ids, keys: Array.from(new Set(keys)), analyses, types };
    }, undo: () => store?.undo(), redo: () => store?.redo(), save: () => save(), status: () => `${current().name} · ${current().mode} · ${current().elements.length} 器件 · ${tasks.busy ? '计算中' : '空闲'}` });
function refreshMaterials(): void { renderMaterials(el('material-library'), current(), description, edit); }
function showMaterials(): void { refreshMaterials(); dialog('materials-dialog').showModal(); }
function wire(): void {
    const click = (id: string, fn: () => void | Promise<void>) => el(id).onclick = safe(fn);
    click('toggle-tree', () => { const tree = el('element-tree'); tree.hidden = !tree.hidden; el('toggle-tree').textContent = tree.hidden ? '表面导航 ▸' : '表面导航 ▾'; el('toggle-tree').setAttribute('aria-expanded', String(!tree.hidden)); });
    click('materials', showMaterials);
    click('analysis-settings-toggle', () => { const d = el<HTMLDetailsElement>('analysis-settings'); d.open = !d.open; });
    click('view-2d', () => setView('2d'));
    click('view-3d', () => setView('3d'));
    click('fit', () => activeView === '2d' ? view2.fit() : view3?.fit());
    click('fit-selected', () => activeView === '2d' ? view2.fit(true) : view3?.fit(true));
    choice('projection-plane').onchange = () => view2.setPlane(choice('projection-plane').value);
    choice('label-mode').onchange = () => {
        const m = choice('label-mode').value as 'all' | 'active' | 'none';
        view2.setLabelMode(m);
        view3?.setLabelMode(m);
    };
    for (const id of ['ray-color-by', 'ray-colormap', 'show-lost'])
        el(id).onchange = attachPaths;
    choice('mode').onchange = safe(async () => {
        try {
            await switchMode(choice('mode').value as Mode);
        }
        finally {
            chrome();
        }
    });
    input('model-name').onchange = () => edit('模型名称', m => m.name = input('model-name').value);
    choice('model-select').onchange = () => { const id = choice('model-select').value; description = null; descriptionKey = ''; fitNext = true; selection.selected = null; store?.transaction('切换模型', (_, p) => p.active_model_id = id); selectInitialProjection(); };
    click('clone-model', () => {
        if (!store)
            return;
        description = null;
        descriptionKey = '';
        fitNext = true;
        selection.selected = null;
        store.transaction('克隆模型方案', (_, p) => { cloneProjectModel(p); });
        selectInitialProjection();
        status('已克隆当前模型为工程内的新对比方案');
    });
    click('delete-model', () => {
        if (!store || store.project.models.length < 2)
            return;
        description = null;
        descriptionKey = '';
        fitNext = true;
        selection.selected = null;
        store.transaction('删除模型方案', (_, p) => { removeProjectModel(p); });
        selectInitialProjection();
        status('已移除子模型方案；可撤销恢复');
    });
    document.querySelectorAll<HTMLElement>('[data-settings]').forEach(b => b.onclick = () => setSettings(b.dataset.settings as 'system' | 'surface'));
    document.querySelectorAll<HTMLElement>('[data-dock]').forEach(b => b.onclick = () => dock(b.dataset.dock!));
    document.querySelectorAll<HTMLElement>('[data-close]').forEach(b => b.onclick = () => dialog(b.dataset.close!).close());
    choice('analysis-kind').onchange = () => { analysis.kind = choice('analysis-kind').value; renderAnalyses(); };
    choice('analysis-field').onchange = () => { analysis.fieldId = choice('analysis-field').value; renderAnalyses(); };
    choice('mtf-model').onchange = () => { analysis.mtfModel = choice('mtf-model').value; renderAnalyses(); };
    choice('detector').onchange = () => { analysis.detectorId = choice('detector').value; renderAnalyses(); };
    click('trace', () => run('trace'));
    click('calculate', () => run());
    click('cancel', () => { tasks.cancel(); status('任务已取消；迟到结果不会覆盖当前模型'); chrome(); });
    click('undo', () => store?.undo());
    click('redo', () => store?.redo());
    click('save', () => save());
    click('save-as', () => save(true));
    click('open', () => input('open-file').click());
    input('open-file').onchange = safe(async () => {
        const file = input('open-file').files?.[0];
        if (file) {
            try { if (await load(JSON.parse(await file.text()), true)) status('已打开 ' + file.name); }
            finally { input('open-file').value = ''; }
        }
    });
    click('apply-json', async () => { const d = await importDocument(JSON.parse(el<HTMLTextAreaElement>('model-json').value)); edit('应用 JSON', m => Object.assign(m, d.model)); });
    click('runtime', async () => { await runtimeRefresh(); dialog('runtime-dialog').showModal(); });
    click('runtime-refresh', runtimeRefresh);
    click('runtime-select', async () => { await api('runtime/select', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' }); status('已打开本机 Python 选择窗口'); });
    click('examples', () => dialog('examples-dialog').showModal());
    click('add-element', () => dialog('add-dialog').showModal());
    click('add-surface', () => add('interface'));
    click('duplicate-element', () => duplicate());
    click('delete-element', () => remove());
    click('coefficient-columns', () => table.locateExtensions());
    click('littrow-align', async () => { const msg = await littrowAlign(); status(msg); log(msg); });
    input('coordinate-view').onchange = () => { table.coordinateView = input('coordinate-view').checked; renderEditors(); };
    click('new', async () => { await load(blankModel()); });
    click('move-up', () => reorder(-1));
    click('move-down', () => reorder(1));
    click('restore-draft', async () => {
        if (pendingDraft && store && await files.allowReplace()) {
            installProject(pendingDraft.project, true, pendingDraft);
            el('draft-banner').hidden = true;
            await refreshGeometry();
        }
    });
    click('last-valid', async () => {
        if (pendingDraft?.last_valid_project && store && await files.allowReplace()) {
            const draft = { ...pendingDraft, project: pendingDraft.last_valid_project };
            installProject(draft.project, true, draft);
            el('draft-banner').hidden = true;
            await refreshGeometry();
        }
    });
    click('dismiss-draft', () => { el('draft-banner').hidden = true; });
    click('export-result', () => {
        const r = activeResult();
        if (r)
            download(JSON.stringify(r, null, 2), current().id + '-' + analysis.operation() + '.json');
    });
    click('export-csv', async () => {
        const r = activeResult();
        if (!r)
            return;
        const op = analysis.operation();
        const cameraMap = analysis.kind === 'amplitudes' && (r as OpticalTrace).interference?.some(row => row.pixel_power);
        const kind = op === 'trace' ? (cameraMap ? 'interference' : 'hits') : op === 'performance' ? 'performance' : op === 'scan' ? 'scan' : op === 'wave' ? 'field' : null;
        if (!kind)
            throw Error('补偿请导出完整 JSON');
        const exported = await api<{
            content: string;
        }>('export', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ result: r, kind }) });
        download(exported.content, current().id + '-' + kind + '.csv', 'text/csv;charset=utf-8');
    });
    click('export-layout', async () => {
        if (activeView === '2d')
            download(svgBlob(view2.svg), current().id + '-layout.svg');
        else if (view3)
            download(await imageBlob(view3.canvas()), current().id + '-layout.png');
    });
    click('export-analysis', () => {
        if (analysis.lastSvg)
            download(svgBlob(analysis.lastSvg), current().id + '-' + analysis.kind + '.svg');
    });
    click('copy-analysis', async () => {
        if (analysis.lastSvg) {
            await copyImage(analysis.lastSvg);
            status('图片已复制');
        }
    });
    el<HTMLFormElement>('command-form').onsubmit = e => { e.preventDefault(); const line = input('command').value; input('command').value = ''; log('› ' + line); safe(async () => log(await commands.execute(line)))(); };
    input('command').onkeydown = e => {
        if (e.key === 'ArrowUp' || e.key === 'ArrowDown') {
            e.preventDefault();
            input('command').value = commands.historyStep(e.key === 'ArrowUp' ? -1 : 1, input('command').value);
        }
        else if (e.key === 'Tab') {
            const completed = commands.complete(input('command').value);
            if (completed !== input('command').value) {
                e.preventDefault();
                input('command').value = completed;
            }
        }
    };
    window.addEventListener('beforeunload', e => {
        if (store?.dirty) {
            store.persist();
            e.preventDefault();
            e.returnValue = '';
        }
    });
    const hasUncommittedText = (active: Element | null): boolean => {
        if (!active)
            return false;
        if (active instanceof HTMLTextAreaElement)
            return true;
        if (active instanceof HTMLInputElement) {
            if (active.id === 'command')
                return active.value.trim().length > 0;
            if (active.dataset.committedValue !== undefined)
                return active.value !== active.dataset.committedValue;
        }
        return false;
    };
    window.addEventListener('keydown', e => {
        if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 's') {
            e.preventDefault();
            safe(() => save(e.shiftKey))();
        }
        if ((e.ctrlKey || e.metaKey) && !hasUncommittedText(document.activeElement)) {
            if (e.key.toLowerCase() === 'z') {
                e.preventDefault();
                e.shiftKey ? store?.redo() : store?.undo();
            }
            if (e.key.toLowerCase() === 'y') {
                e.preventDefault();
                store?.redo();
            }
        }
        if (e.key === 'Escape')
            el('pick-list').hidden = true;
    });
    el('error').onclick = () => error();
    installPaneLayout(el('workspace'), localStorage);
}
async function examples(): Promise<void> {
    const native = await api<Array<{
        id: string;
        name: string;
    }>>('examples'), space = await api<Array<{
        id: string;
        name: string;
    }>>('examples/nonsequential');
    for (const [e, path] of [...native.map(e => [e, 'examples/' + e.id] as const), ...space.map(e => [e, 'examples/nonsequential/' + e.id] as const)]) {
        const b = button(e.name, safe(async () => { await load(await api(path)); dialog('examples-dialog').close(); }));
        b.dataset.example = path;
        el('example-list').append(b);
    }
    el('add-list').append(button('显式光学界面', safe(() => add('interface'))));
    elementCatalog.forEach(t => el('add-list').append(button(t.name, safe(() => add(t.type)))));
}
async function start(): Promise<void> {
    wire();
    setView(activeView);
    if (location.protocol === 'file:') {
        error('请使用同目录“启动光路.vbs”选择 Python 并打开本机服务。');
        return;
    }
    await runtimeRefresh();
    if (!connected)
        return;
    try {
        await load(await api('examples/refractive'), true);
        pendingDraft = store!.pending();
        if (pendingDraft) {
            el('draft-banner').hidden = false;
            el('last-valid').hidden = !pendingDraft.last_valid_project;
        }
        await examples();
        log(commandHelp);
        await run('trace');
        status('模型已载入。点击“计算”建立像质分析。');
    }
    catch (e) {
        error((e as Error).message);
        status('初始化未完成；可打开 Python 环境窗口或刷新重试。');
    }
}
void start();
