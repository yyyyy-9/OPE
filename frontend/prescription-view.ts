/** One surface table for both workspaces; type-specific columns share bindings. */
import { node, select, scalarInput, format } from './ui-elements.js';
import { elementOptions, physicalContract, type OpticalModel, type SurfaceRow, type Selection, type JsonValue, type PhysicalElement } from './physical-model.js';
import { radiusBinding, geometryKind, geometryChoices, surfaceType, surfaceOptionsFor, opticalBindings, extendedBindings, apertureBindings, readBinding, type PropertyBinding } from './property-bindings.js';
export interface PrescriptionActions {
    select: (row: SurfaceRow, reveal?: boolean) => void;
    hover: (ids: string[]) => void;
    property: (row: SurfaceRow, binding: PropertyBinding, value: JsonValue) => void;
    geometry: (row: SurfaceRow, kind: string) => void;
    type: (row: SurfaceRow, type: string) => void;
    surfaceType: (row: SurfaceRow, type: string) => void;
    rotation: (id: string, axis: number, value: number) => void;
    name: (id: string, name: string) => void;
    enabled: (id: string, enabled: boolean) => void;
    interval: (row: SurfaceRow, value: number) => void;
    pose: (id: string, axis: number, value: number) => void;
}
export class PrescriptionView {
    private table = node('table', 'prescription-table');
    private head = node('thead');
    private body = node('tbody');
    private header = node('tr');
    private rows: SurfaceRow[] = [];
    private model: OpticalModel | null = null;
    private selection: Selection | null = null;
    private signature = '';
    coordinateView = false;
    geometryReady = true;
    constructor(private host: HTMLElement, private actions: PrescriptionActions) {
        this.head.append(this.header); this.table.append(this.head, this.body); host.append(this.table);
        this.table.setAttribute('aria-label', '光学表面处方');
        this.table.addEventListener('keydown', event => this.navigate(event));
    }
    private navigate(event: KeyboardEvent): void {
        const target = event.target as HTMLElement;
        const tr = target.closest<HTMLTableRowElement>('tr[data-surface]');
        if (!tr) return;
        // Native selects and numeric editors keep their ordinary arrow keys.
        // Alt+Up/Down is an explicit same-column jump to another surface.
        if (!['ArrowUp', 'ArrowDown'].includes(event.key) || (!event.altKey && target !== tr)) return;
        const rows = Array.from(this.body.rows), at = rows.indexOf(tr), next = rows[at + (event.key === 'ArrowDown' ? 1 : -1)];
        if (!next) return;
        event.preventDefault();
        const col = target.closest<HTMLTableCellElement>('td')?.cellIndex;
        const control = col === undefined ? null : next.cells[col]?.querySelector<HTMLElement>('input:not(:disabled),select:not(:disabled)');
        (control || next).focus({ preventScroll: true });
        this.actions.select(this.rows.find(row => row.id === next.dataset.surface)!, false);
        next.scrollIntoView({ block: 'nearest', inline: 'nearest' });
    }
    private input(element: PhysicalElement, row: SurfaceRow, binding: PropertyBinding): HTMLElement {
        const value = readBinding(element, binding), change = (v: JsonValue) => this.actions.property(row, binding, v);
        const control = binding.type === 'select' ? select(String(value ?? ''), binding.choices || {}, change) : scalarInput(value, binding.type, change);
        control.dataset.surface = row.id;
        control.dataset.property = binding.key;
        control.setAttribute('aria-label', `${row.id} ${binding.label}`);
        control.addEventListener('focus', () => this.actions.select(row, false));
        control.addEventListener('click', e => e.stopPropagation());
        return control;
    }
    render(model: OpticalModel, rows: SurfaceRow[]): void {
        this.model = model;
        this.rows = rows;
        this.signature = '';
        const top = this.host.scrollTop, left = this.host.scrollLeft;
        this.header.replaceChildren();
        const titles = ['启用', '面 ID', '名称', '表面类型', 'R / mm', ...(this.coordinateView ? ['X / mm', 'Y / mm', 'Z / mm', 'Rx / °', 'Ry / °', 'Rz / °'] : ['间隔 T / mm']), '面后 / 玻璃材料', '孔径 / mm'];
        for (const title of titles)
            this.header.append(node('th', '', title));
        this.body.replaceChildren();
        for (const [index, row] of rows.entries()) {
            const element = model.elements.find(e => e.id === row.element_id);
            if (!element)
                continue;
            const tr = node('tr');
            tr.dataset.surface = row.id;
            tr.dataset.element = element.id;
            tr.tabIndex = 0;
            const cell = (control: Node) => { const td = node('td'); td.append(control); tr.append(td); return td; };
            const enabled = scalarInput(element.enabled, 'boolean', v => this.actions.enabled(element.id, !!v));
            enabled.setAttribute('aria-label', `${row.id} 启用`);
            cell(enabled);
            cell(node('span', 'surface-id', row.id));
            const name = scalarInput(element.name, 'text', v => this.actions.name(element.id, String(v)));
            name.setAttribute('aria-label', `${row.id} 名称`);
            cell(name);
            const type = select(surfaceType(element, row, model), surfaceOptionsFor(element), value => this.actions.surfaceType(row, value));
            type.setAttribute('aria-label', `${row.id} 表面类型`);
            type.dataset.surface = row.id;
            type.dataset.property = 'surface_type';
            type.addEventListener('focus', () => this.actions.select(row, false));
            cell(type);
            const optical = opticalBindings(element, row, model);
            const radius = radiusBinding(element, row);
            cell(radius ? this.input(element, row, radius) : node('span', 'muted', '—'));
            if (this.coordinateView) {
                for (let axis = 0; axis < 3; axis++) {
                    const control = scalarInput(row.position_mm[axis], 'number', v => this.actions.pose(element.id, axis, Number(v)));
                    control.disabled = !this.geometryReady || element.type !== 'interface' && ['back', 'edge'].includes(row.face);
                    control.setAttribute('aria-label', `${row.id} ${['X', 'Y', 'Z'][axis]}`);
                    control.title = '器件全局位置；实体后表面由位置、厚度和姿态共同生成';
                    cell(control);
                }
                for (let axis = 0; axis < 3; axis++) {
                    const control = scalarInput(row.rotation_deg[axis], 'number', v => this.actions.rotation(element.id, axis, Number(v)));
                    control.disabled = !this.geometryReady || element.type !== 'interface' && ['back', 'edge'].includes(row.face);
                    control.setAttribute('aria-label', `${row.id} R${['x', 'y', 'z'][axis]}`);
                    cell(control);
                }
            }
            else {
                const next = rows[index + 1], distance = next ? row.normal.reduce((sum, n, j) => sum + n * (next.position_mm[j] - row.position_mm[j]), 0) : null;
                const control = scalarInput(distance, 'number', v => this.actions.interval(row, Number(v)));
                control.disabled = !this.geometryReady || distance === null;
                control.title = '到下一面顶点在本面法线上的有符号投影；编辑会沿该法线平移后续器件，非光程';
                control.setAttribute('aria-label', `${row.id} 间隔`);
                cell(control);
            }
            const medium = optical.find(p => p.key === 'medium_id' || p.key === 'medium_after' || p.key === 'medium_after_id');
            cell(medium ? this.input(element, row, medium) : node('span', 'muted', '—'));
            const aperture = apertureBindings(element)[0];
            cell(aperture ? this.input(element, row, aperture) : node('span', 'muted', '—'));
            tr.onclick = () => this.actions.select(row);
            tr.onpointerenter = () => this.actions.hover([row.id]);
            tr.onpointerleave = () => this.actions.hover([]);
            tr.onfocus = () => this.actions.select(row, false);
            tr.addEventListener('focusin', () => this.actions.select(row, false));
            this.body.append(tr);
        }
        this.host.scrollTop = top;
        this.host.scrollLeft = left;
        this.select(this.selection, false);
    }
    select(selection: Selection | null, reveal = true): void {
        this.selection = selection;
        let chosen: HTMLElement | null = null;
        for (const tr of Array.from(this.body.children) as HTMLTableRowElement[]) {
            const active = selection?.surfaceId ? tr.dataset.surface === selection.surfaceId : tr.dataset.element === selection?.elementId;
            tr.classList.toggle('selected', active);
            if (active)
                chosen = tr;
        }
        this.extensions();
        if (reveal)
            chosen?.scrollIntoView({ block: 'nearest', inline: 'nearest' });
    }
    private extensions(): void {
        if (!this.model)
            return;
        const row = this.rows.find(r => r.id === this.selection?.surfaceId) || this.rows.find(r => r.element_id === this.selection?.elementId);
        const element = this.model.elements.find(e => e.id === row?.element_id);
        const specs = row && element ? extendedBindings(element, row, this.model) : [];
        const signature = specs.map(s => s.key + ':' + s.label).join('|');
        if (signature === this.signature)
            return;
        this.signature = signature;
        this.header.querySelectorAll('.extension').forEach(n => n.remove());
        this.body.querySelectorAll('.extension').forEach(n => n.remove());
        for (const spec of specs) {
            const th = node('th', 'extension', spec.label);
            th.dataset.property = spec.key;
            this.header.append(th);
        }
        for (const tr of Array.from(this.body.children) as HTMLTableRowElement[]) {
            const item = this.rows.find(r => r.id === tr.dataset.surface)!, owner = this.model.elements.find(e => e.id === item.element_id)!;
            const values = extendedBindings(owner, item, this.model);
            for (const spec of specs) {
                const td = node('td', 'extension'), found = values.find(s => s.key === spec.key);
                td.append(found ? this.input(owner, item, found) : node('span', 'muted', '—'));
                tr.append(td);
            }
        }
    }
    highlight(ids: string[]): void {
        for (const tr of Array.from(this.body.children) as HTMLTableRowElement[])
            tr.classList.toggle('hovered', ids.includes(tr.dataset.surface || ''));
    }
    locateExtensions(): void {
        const th = this.header.querySelector<HTMLElement>('.extension');
        if (th)
            this.host.scrollLeft += th.getBoundingClientRect().left - this.host.getBoundingClientRect().left - 90;
    }
}
