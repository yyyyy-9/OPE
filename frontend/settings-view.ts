/** Source, fields, media and selected-face forms all write one physical model. */
import { node, button, select, scalarInput, field, section, format } from './ui-elements.js';
import { physicalContract, labelOf, nameOfType, object, vector, elementFor, type OpticalModel, type Selection, type SurfaceRow, type JsonValue, type ModelDescription } from './physical-model.js';
import { geometryKind, surfaceTypeLabel, isReflectionGrating, type PropertyBinding } from './property-bindings.js';
import { fieldType, fieldAngles, setFieldAngle, changeFieldType, fieldLabel } from './field-labels.js';
import { renderExtendedSource } from './extended-source.js';
import { checkWavelength, nextWavelength, spectralDomain } from './material-spectrum.js';
export interface SettingsActions {
    edit: (label: string, action: (model: OpticalModel) => void) => void;
    select: (elementId: string, surfaceId: string | null) => void;
    property: (row: SurfaceRow, b: PropertyBinding, v: JsonValue) => void;
    geometry: (row: SurfaceRow, kind: string) => void;
    type: (row: SurfaceRow, type: string) => void;
    add: () => void;
    remove: () => void;
    duplicate: () => void;
    coefficient: () => void;
    locate: (row: SurfaceRow, extensions: boolean) => void;
    materials: () => void;
    littrow?: () => void;
}
export class SettingsView {
    tab: 'system' | 'surface' = 'system';
    private expanded = new Map<string, boolean>();
    private modelId = '';
    constructor(private host: HTMLElement, private tree: HTMLElement, private actions: SettingsActions) { }
    private section(key: string, title: string, open = true): ReturnType<typeof section> {
        const id = this.modelId + ':' + this.tab + ':' + key;
        const out = section(title, this.expanded.get(id) ?? open);
        out.details.dataset.settingsSection = id;
        out.details.addEventListener('toggle', () => this.expanded.set(id, out.details.open));
        return out;
    }
    render(model: OpticalModel, description: ModelDescription | null, selection: Selection | null): void {
        this.host.querySelectorAll<HTMLDetailsElement>('details[data-settings-section]').forEach(d => this.expanded.set(d.dataset.settingsSection!, d.open));
        this.modelId = model.id;
        this.host.dataset.context = model.id + ':' + this.tab + ':' + (this.tab === 'surface' ? (selection?.surfaceId || selection?.elementId || '') : 'source');
        const scroll = this.host.scrollTop;
        this.host.replaceChildren();
        const edit = (label: string, fn: (m: OpticalModel) => void) => this.actions.edit(label, fn);
        if (this.tab === 'surface') {
            const element = elementFor(model, selection), rows = (description?.surfaces || []).filter(s => s.element_id === element?.id), row = rows.find(s => s.id === selection?.surfaceId) || rows[0];
            if (!element) {
                this.host.append(node('p', 'empty', '在布局、表格或器件树中选择一个面。'));
                this.renderTree(model, description?.surfaces || [], selection);
                return;
            }
            const identity = node('div', 'inspector-identity');
            identity.append(node('strong', '', element.name), node('span', 'muted', row?.id || element.id));
            this.host.append(identity);
            if (row) {
                this.host.append(node('p', 'inspector-summary', surfaceTypeLabel(element, row, model)));
                this.host.append(node('p', 'muted', `全局坐标 (${row.position_mm.map(v => format(v)).join(', ')}) mm`));
                const locate = node('div', 'button-row surface-locate');
                locate.append(button('在处方中编辑', () => this.actions.locate(row, false)), button('查看面型参数', () => this.actions.locate(row, true)));
                this.host.append(locate);
                if (element.type === 'interface' && geometryKind(element, row, model) === 'asphere')
                    this.host.append(button('增加更高偶次系数', this.actions.coefficient));
                if (isReflectionGrating(element) && this.actions.littrow)
                    this.host.append(button('设为 Littrow 自准直倾角', this.actions.littrow));
            }
            this.host.append(node('p', 'note', '器件与表面的参数统一在下方处方表编辑。'));
        }
        else {
            const s = model.illumination, domain = spectralDomain(model);
            const addSource = (key: string, type: 'number' | 'text' | 'boolean' = 'number', choices?: Record<string, string>) => {
                const v = s[key], change = (value: JsonValue) => edit('光源 ' + key, m => {
                    if (key === 'lambda_nm') checkWavelength(Number(value), domain);
                    m.illumination[key] = value;
                    if (key === 'kind' && value === 'finite')
                        m.illumination.sampling = 'grid';
                });
                const control = choices ? select(String(v), choices, change) : scalarInput(v, type, change);
                control.dataset.source = key;
                control.setAttribute('aria-label', labelOf(key));
                return field(labelOf(key), control);
            };
            const input = this.section('source', '光源与取样');
            if (s.kind !== 'point')
                input.body.append(addSource('shape', 'text', physicalContract.enums.source_shape));
            if (s.kind === 'point') {
                input.body.append(addSource('sampling', 'text', physicalContract.enums.sampling));
                if (s.sampling === 'hexapolar') {
                    input.body.append(addSource('rings'), addSource('cone_half_angle_rad'));
                }
            }
            if (s.kind !== 'point' || s.sampling !== 'hexapolar')
                for (const key of (s.extended && object(s.extended).angular === 'rays' ? ['width_mm', 'height_mm'] : ['width_mm', 'height_mm', 'samples_x', 'samples_y']))
                    input.body.append(addSource(key));
            renderExtendedSource(input.body,model,edit);
            const advanced = this.section('source-advanced', '高级释放条件', false);
            for (const key of ['position', 'rotation']) {
                const wrap = node('div', 'vector-fields');
                vector(s[key]).forEach((v, i) => wrap.append(field(['X', 'Y', 'Z'][i], scalarInput(v, 'number', value => edit('光源坐标', m => (m.illumination[key] as JsonValue[])[i] = value)))));
                advanced.body.append(node('small', 'muted', labelOf(key)), wrap);
            }
            if (s.kind !== 'point' && !s.extended)
                for (const key of ['divergence_x_mrad', 'divergence_y_mrad'])
                    advanced.body.append(addSource(key));
            input.body.append(advanced.details);
            const fields = this.section('fields', '视场');
            const kind = fieldType(model);
            const types = select(kind, physicalContract.enums.field_type, value => {
                if (value === kind)
                    return;
                if (!window.confirm('切换视场类型会重置全部视场的坐标与倾角，并将光源改为' + (value === 'angle' ? '准直光束。' : (s.extended ? '有限距离物点，同时移除扩展光源分布。' : '有限距离物点。')) + '此操作可撤销。是否继续？')) {
                    types.value = kind;
                    return;
                }
                edit('切换视场类型', m => changeFieldType(m, value));
            });
            types.dataset.fieldType = '';
            fields.body.append(field('视场定义', types), node('p', 'note', kind === 'angle' ? '视场角定义主传播方向。光源截面与方向分布在下方设置。' : '物高为全局 X/Y 坐标，光线从有限距离物点释放。'));
            const fvalues = (s.fields || []) as JsonValue[];
            fvalues.forEach((value, index) => {
                const f = object(value), card = node('div', 'field-card');
                card.dataset.fieldId = String(f.id);
                const head = node('div', 'field-card-head');
                head.append(node('strong', '', fieldLabel(model, String(f.id))));
                if (fvalues.length > 1) {
                    const rm = button('×', () => edit('删除视场', m => (m.illumination.fields as JsonValue[]).splice(index, 1)));
                    rm.className = 'icon-delete';
                    rm.title = '删除视场';
                    rm.setAttribute('aria-label', '删除视场');
                    head.append(rm);
                }
                card.append(head);
                const coords = node('div', 'vector-fields'), pos = vector(s.position), offset = vector(f.offset_mm || [0, 0, 0]), angles = fieldAngles(f);
                for (const axis of [0, 1]) {
                    const ctl = scalarInput(kind === 'angle' ? angles[axis] : pos[axis] + offset[axis], 'number', v => edit('视场坐标', m => {
                        const current = object((m.illumination.fields as JsonValue[])[index]);
                        if (kind === 'angle')
                            setFieldAngle(current, axis, Number(v));
                        else
                            (current.offset_mm as JsonValue[])[axis] = Number(v) - vector(m.illumination.position)[axis];
                    }));
                    ctl.dataset.fieldCoordinate = String(axis);
                    coords.append(field(['X', 'Y'][axis] + (kind === 'angle' ? ' / °' : ' / mm'), ctl));
                }
                card.append(coords);
                const fadvanced = this.section('field:' + f.id, '高级条件', false);
                const solved = (description?.model.illumination.fields as JsonValue[] | undefined)?.map(object).find(item => item.id === f.id);
                const policy = String(f.pupil_aiming || solved?.pupil_aiming || 'manual');
                if (kind === 'angle' && model.analysis.stop_id) {
                    fadvanced.body.append(field('入瞳瞄准', select(policy, {stop: '自动瞄准光阑中心', manual: '手动发射偏移'}, value => edit('视场瞄准', m => {
                        const current = object((m.illumination.fields as JsonValue[])[index]);
                        if (value === 'manual' && solved) {
                            current.offset_mm = [...vector(solved.offset_mm)];
                            if (solved.wavelength_offsets) current.wavelength_offsets = structuredClone(solved.wavelength_offsets);
                            else delete current.wavelength_offsets;
                        }
                        current.pupil_aiming = value;
                    }))));
                }
                for (const key of ['offset_mm', 'tilt_deg'] as const) {
                    if (key === 'offset_mm' && policy === 'stop' && kind === 'angle') {
                        const shift = vector(solved?.offset_mm || f.offset_mm);
                        fadvanced.body.append(node('small', 'muted', `发射偏移 (${shift.map(v=>format(v)).join(', ')}) mm · STOP ${model.analysis.stop_id}`));
                        continue;
                    }
                    if (kind === 'angle' && key === 'tilt_deg')
                        continue;
                    const inputs = node('div', 'vector-fields');
                    vector(f[key] || (key === 'offset_mm' ? [0, 0, 0] : [0, 0])).forEach((v, axis) => {
                        if (kind !== 'angle' && key === 'offset_mm' && axis !== 2)
                            return;
                        inputs.append(field((key === 'offset_mm' ? ['ΔX / mm', 'ΔY / mm', 'ΔZ / mm'] : ['Rx / °', 'Ry / °'])[axis], scalarInput(v, 'number', v => edit('视场高级条件', m => {
                            const current = object((m.illumination.fields as JsonValue[])[index]);
                            current[key] ??= key === 'offset_mm' ? [0, 0, 0] : [0, 0];
                            (current[key] as JsonValue[])[axis] = v;
                        }))));
                    });
                    fadvanced.body.append(inputs);
                }
                fadvanced.body.append(field('功率权重', scalarInput(f.weight, 'number', v => edit('视场权重', m => object((m.illumination.fields as JsonValue[])[index]).weight = v))));
                card.append(fadvanced.details);
                fields.body.append(card);
            });
            if (fvalues.length < physicalContract.limits.fields)
                fields.body.append(button('＋ 视场', () => edit('增加视场', m => {
                    const all = m.illumination.fields as JsonValue[];
                    let i = all.length;
                    while (all.some(f => object(f).id === 'field_' + i))
                        i++;
                    all.push({ id: 'field_' + i, ...(kind === 'angle' && m.analysis.stop_id ? {pupil_aiming: 'stop'} : {}), offset_mm: [0, 0, 0], tilt_deg: [0, 0], weight: 1 });
                })));
            this.host.append(fields.details);
            this.host.append(input.details);
            const spectral = this.section('spectrum', '波长与谱权重');
            spectral.body.append(addSource('lambda_nm'));
            if (domain) spectral.body.append(node('small','muted',`材料数据范围 ${domain[0]} 至 ${domain[1]} nm`));
            if (Array.isArray(s.wavelengths_nm)) {
                const lambdas = vector(s.wavelengths_nm), weights = Array.isArray(s.wavelength_weights) ? vector(s.wavelength_weights) : lambdas.map(() => 1);
                lambdas.forEach((lam, i) => {
                    const row = node('div', 'spectral-row');
                    row.append(field('nm', scalarInput(lam, 'number', v => {
                        checkWavelength(Number(v), domain);
                        if (lambdas.some((w,j) => j !== i && w === v)) throw Error('离散波长不能重复。');
                        edit('波长', m => (m.illumination.wavelengths_nm as JsonValue[])[i] = v);
                    })), field('权重', scalarInput(weights[i], 'number', v => edit('谱权重', m => { m.illumination.wavelength_weights ??= weights; (m.illumination.wavelength_weights as JsonValue[])[i] = v; }))));
                    if (lambdas.length > 1) {
                        const rmWave = button('×', () => edit('删除波长', m => {
                            (m.illumination.wavelengths_nm as JsonValue[]).splice(i, 1);
                            if (Array.isArray(m.illumination.wavelength_weights))
                                m.illumination.wavelength_weights.splice(i, 1);
                        }));
                        rmWave.className = 'icon-delete';
                        rmWave.title = '删除波长';
                        row.append(rmWave);
                    }
                    spectral.body.append(row);
                });
                if (lambdas.length < physicalContract.limits.wavelengths) {
                    const candidate = nextWavelength(lambdas, domain);
                    const addWave = button('＋ 波长', () => edit('增加波长', m => {
                        if (candidate === null) return;
                        (m.illumination.wavelengths_nm as JsonValue[]).push(candidate);
                        if (Array.isArray(m.illumination.wavelength_weights))
                            m.illumination.wavelength_weights.push(1);
                    }));
                    addWave.disabled = candidate === null;
                    addWave.title = candidate === null ? '请先在材料库增加折射率采样点' : `新增 ${format(candidate,12)} nm`;
                    spectral.body.append(addWave);
                }
                spectral.body.append(button('改为 Gaussian 谱取样', () => edit('谱定义', m => { delete m.illumination.wavelengths_nm; delete m.illumination.wavelength_weights; })));
            }
            else {
                for (const key of ['span_pm', 'spectrum_fwhm_pm', 'wavelength_count'])
                    spectral.body.append(addSource(key));
                if (description)
                    spectral.body.append(button('编辑离散波长表', () => edit('离散谱', m => { m.illumination.wavelengths_nm = description.spectrum.map(p => p.wavelength_nm); m.illumination.wavelength_weights = description.spectrum.map(p => p.weight); })));
            }
            this.host.append(spectral.details);
            const media = this.section('materials', '材料库', false);
            media.body.append(node('p', 'muted', `${Object.keys(model.media).length} 种材料，由表面的材料列引用。`), button('管理材料', this.actions.materials));
            this.host.append(media.details);
            const tracing = this.section('tracing', '追迹规则', false);
            if (Array.isArray(model.tracing.sequence) && model.tracing.sequence.length) {
                tracing.body.append(node('p', 'note', `已指定 ${model.tracing.sequence.length} 步实际传播路线。`));
                if (model.elements.every(e => !e.enabled || e.type === 'interface'))
                    tracing.body.append(button('按处方表顺序', () => edit('恢复处方表面序', m => { delete m.tracing.sequence; })));
            }
            for (const [key, value] of Object.entries(model.tracing)) {
                if (model.mode === 'sequential' && model.elements.every(e => !e.enabled || e.type === 'interface') && key !== 'max_paths')
                    continue;
                if (['sequence', 'propagation', 'ambient_index'].includes(key) || typeof value === 'object')
                    continue;
                const ctl = scalarInput(value, typeof value === 'boolean' ? 'boolean' : typeof value === 'number' ? 'number' : 'text', v => edit('追迹规则', m => m.tracing[key] = v));
                tracing.body.append(field(labelOf(key), ctl));
            }
            this.host.append(tracing.details);
        }
        this.host.scrollTop = scroll;
        this.renderTree(model, description?.surfaces || [], selection);
    }
    private renderTree(model: OpticalModel, rows: SurfaceRow[], selection: Selection | null): void {
        const top = this.tree.scrollTop;
        this.tree.replaceChildren();
        for (const element of model.elements) {
            const item = node('div', 'tree-element');
            const elementRows = rows.filter(r => r.element_id === element.id);
            if (elementRows.length === 1) {
                const row = elementRows[0];
                const b = button((element.enabled ? '' : '○ ') + element.name, () => this.actions.select(element.id, row.id), 'tree-surface tree-single');
                b.dataset.surface = row.id;
                b.dataset.element = element.id;
                b.title = row.id + ' · ' + surfaceTypeLabel(element, row);
                b.classList.toggle('selected', row.id === selection?.surfaceId || selection?.elementId === element.id && !selection.surfaceId);
                item.append(b);
                this.tree.append(item);
                continue;
            }
            const parent = button((element.enabled ? '' : '○ ') + element.name, () => this.actions.select(element.id, null), 'tree-parent');
            parent.dataset.element = element.id;
            parent.classList.toggle('selected', selection?.elementId === element.id && !selection.surfaceId);
            parent.title = nameOfType(element.type) + ' · ' + element.id;
            item.append(parent);
            for (const row of elementRows) {
                const b = button(row.id + ' · ' + ((physicalContract.interactions as Record<string, string>)[row.interaction] || row.interaction), () => this.actions.select(element.id, row.id), 'tree-surface');
                b.dataset.surface = row.id;
                b.classList.toggle('selected', row.id === selection?.surfaceId);
                item.append(b);
            }
            this.tree.append(item);
        }
        this.tree.scrollTop = top;
    }
    highlight(selection: Selection | null, reveal = false): void {
        this.tree.querySelectorAll<HTMLElement>('[data-surface],[data-element]').forEach(e => {
            const on = e.dataset.surface ? e.dataset.surface === selection?.surfaceId : e.dataset.element === selection?.elementId && !selection?.surfaceId;
            e.classList.toggle('selected', !!on);
            if (on && reveal)
                e.scrollIntoView({ block: 'nearest' });
        });
    }
}
