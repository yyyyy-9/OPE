/** Equal-scale projections of Python meshes. No sag/intersection model in UI. */
import { isReceivedPath, isReferenceStage, type DisplayFrame, type DisplayStage, type Selection, type OpticalPath } from './physical-model.js';
import { color, theme, categoryColor, mappedColor, scientificColors } from './theme.js';
const NS = 'http://www.w3.org/2000/svg';
function svg<K extends keyof SVGElementTagNameMap>(tag: K, attrs: Record<string, string | number> = {}, text?: string): SVGElementTagNameMap[K] {
    const node = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs))
        node.setAttribute(k, String(v));
    if (text !== undefined)
        node.textContent = text;
    return node;
}
export class Layout2D {
    readonly svg = svg('svg', { role: 'img', 'aria-label': '光学布局二维投影' });
    private surfaces = svg('g');
    private bodies = svg('g');
    private rays = svg('g');
    private grid = svg('g');
    private labels = svg('g');
    private background = svg('rect');
    private frame: DisplayFrame | null = null;
    private plane = 'YZ';
    private camera = { x: 0, y: 0, scale: 1 };
    private initialized = false;
    private visiblePaths: OpticalPath[] = [];
    private pathStyle = { colorBy: 'field', palette: 'turbo', showLost: false };
    private selection: Selection | null = null;
    private hovered: string[] = [];
    private labelMode: 'all' | 'active' | 'none' = 'all';
    private resizeObserver: ResizeObserver;
    private onBlur = () => this.cancelGesture();
    private down: {
        pointerId: number;
        button: number;
        x: number;
        y: number;
        cx: number;
        cy: number;
        move: boolean;
        select: boolean;
    } | null = null;
    onSelect: (ids: string[], elementId: string | null) => void = () => { };
    onHover: (ids: string[]) => void = () => { };
    onCursor: (text: string) => void = () => { };
    onViewport: (mmPerPixel: number) => void = () => { };
    constructor(private host: HTMLElement) {
        this.svg.style.touchAction = 'none';
        this.svg.style.userSelect = 'none';
        this.svg.append(this.background, this.grid, this.bodies, this.rays, this.surfaces, this.labels);
        this.host.append(this.svg);
        this.svg.addEventListener('wheel', e => { e.preventDefault(); e.stopPropagation(); const rect = this.host.getBoundingClientRect(), x = e.clientX - rect.left - rect.width / 2, y = e.clientY - rect.top - rect.height / 2; const max = theme.interaction.maxWheelExponent; const multiplier = Math.exp(Math.max(-max, Math.min(max, e.deltaY * theme.interaction.wheelScale))); this.camera.x += x * this.camera.scale * (1 - multiplier); this.camera.y += y * this.camera.scale * (1 - multiplier); this.camera.scale *= multiplier; this.viewport(); }, { passive: false });
        this.svg.addEventListener('pointerdown', e => {
            if (e.button !== 0 && e.button !== 1)
                return;
            e.preventDefault();
            this.cancelGesture();
            this.down = { pointerId: e.pointerId, button: e.button, x: e.clientX, y: e.clientY, cx: this.camera.x, cy: this.camera.y, move: false, select: e.button === 0 && !e.shiftKey && !e.ctrlKey && !e.metaKey };
            this.svg.setPointerCapture(e.pointerId);
        });
        this.svg.addEventListener('pointermove', e => {
            const rect = this.host.getBoundingClientRect();
            if (rect.width > 0 && rect.height > 0) {
                const u = Math.max(1e-8, this.camera.scale);
                const hx = this.camera.x + (e.clientX - rect.left - rect.width / 2) * u;
                const hy = -(this.camera.y + (e.clientY - rect.top - rect.height / 2) * u);
                const [ax, ay] = this.plane === 'XY' ? ['X', 'Y'] : this.plane === 'XZ' ? ['Z', 'X'] : ['Z', 'Y'];
                this.onCursor(`${ax} = ${hx.toFixed(2)}, ${ay} = ${hy.toFixed(2)} mm`);
            }
            if (!this.down) {
                this.onHover(this.candidates(e.clientX, e.clientY));
                return;
            }
            if (e.pointerId !== this.down.pointerId)
                return;
            if (!(e.buttons & (this.down.button === 1 ? 4 : 1))) {
                this.cancelGesture();
                return;
            }
            const d = this.down, dx = e.clientX - d.x, dy = e.clientY - d.y;
            if (Math.hypot(dx, dy) > theme.interaction.dragThresholdPixels)
                d.move = true;
            if (d.move) {
                this.host.dataset.gesture = 'pan';
                this.camera.x = d.cx - dx * this.camera.scale;
                this.camera.y = d.cy - dy * this.camera.scale;
                this.viewport();
            }
        });
        this.svg.addEventListener('pointerup', e => {
            const d = this.down;
            this.cancelGesture();
            if (d && e.pointerId === d.pointerId && d.select && !d.move) {
                const ids = this.candidates(e.clientX, e.clientY);
                const stage = this.frame?.model.stages.find(s => s.id === ids[0]);
                this.onSelect(ids, stage?.componentId || null);
            }
        });
        for (const event of ['pointercancel', 'lostpointercapture'])
            this.svg.addEventListener(event, () => this.cancelGesture());
        this.svg.addEventListener('pointerleave', () => {
            this.onCursor('');
            if (!this.down)
                this.onHover([]);
        });
        window.addEventListener('blur', this.onBlur);
        this.svg.addEventListener('contextmenu', e => e.preventDefault());
        this.svg.addEventListener('auxclick', e => e.preventDefault());
        this.resizeObserver = new ResizeObserver(() => this.viewport());
        this.resizeObserver.observe(host);
    }
    private cancelGesture(): void {
        const previous = this.down;
        this.down = null;
        delete this.host.dataset.gesture;
        if (previous && this.svg.hasPointerCapture(previous.pointerId))
            this.svg.releasePointerCapture(previous.pointerId);
        this.onHover([]);
    }
    private axes(): number[] { return this.plane === 'XY' ? [0, 1] : this.plane === 'XZ' ? [2, 0] : [2, 1]; }
    private project(points: number[][]): string { const [ix, iy] = this.axes(); return points.map(p => `${p[ix]},${-p[iy]}`).join(' '); }
    private curve(stage: DisplayStage): number[][] {
        const m = stage.mesh;
        if (m.sections_mm?.[this.plane])
            return m.sections_mm[this.plane];
        if (m.positions_mm && m.rings && m.segments) {
            const stride = m.segments + 1;
            if (this.plane === 'XY')
                return m.positions_mm.slice(-stride);
            const axis = this.plane === 'YZ' ? m.segments / 4 : 0, other = axis + m.segments / 2;
            const out = [];
            for (let r = m.rings - 1; r >= 0; r--)
                out.push(m.positions_mm[r * stride + other]);
            for (let r = 0; r < m.rings; r++)
                out.push(m.positions_mm[r * stride + axis]);
            return out;
        }
        return m.outlines_mm?.[0] || [];
    }
    setPlane(plane: string): void {
        if (plane === this.plane)
            return;
        this.plane = plane;
        if (this.frame) {
            this.draw();
            this.fit();
        }
    }
    setFrame(frame: DisplayFrame, fit = false): void {
        this.frame = frame;
        this.draw();
        if (fit || !this.initialized)
            this.fit();
        else
            this.viewport();
        this.highlight(this.selection, this.hovered);
    }
    private draw(): void {
        if (!this.frame)
            return;
        this.surfaces.replaceChildren();
        this.bodies.replaceChildren();
        this.labels.replaceChildren();
        const stages = this.frame.model.stages;
        const fillPair = (front: string, back: string, id: string, material = '') => {
            const a = stages.find(s => s.id === front), b = stages.find(s => s.id === back);
            if (a && b) {
                const common = { fill: color('glass'), 'fill-opacity': theme.graphics.glassOpacity, stroke: color('glassEdge'), 'stroke-width': 1, 'vector-effect': 'non-scaling-stroke', 'data-element': id, 'data-body-id': id, 'data-body-surfaces': front + '|' + back };
                const shape = this.plane === 'XY' ? svg('path', { ...common, d: `M${this.project(this.curve(a))}ZM${this.project(this.curve(b))}Z` }) : svg('polygon', { ...common, points: this.project([...this.curve(a), ...this.curve(b).slice().reverse()]) });
                shape.append(svg('title', {}, (material ? material + ' · ' : '') + '通光包络；侧缘为显示连接，非机械外径或新增追迹面'));
                this.bodies.append(shape);
            }
        };
        for (const body of this.frame.model.bodies || []) {
            fillPair(body.front_id, body.back_id, body.id, body.material_name);
        }
        for (const element of this.frame.model.components) {
            if (!['lens', 'plate'].includes(element.type))
                continue;
            const faces = stages.filter(s => s.componentId === element.id && ['front', 'back'].includes(s.face || ''));
            if (faces.length === 2)
                fillPair(faces[0].id, faces[1].id, element.id);
        }
        for (const stage of stages) {
            if (stage.face === 'edge')
                continue;
            const points = this.project(this.curve(stage));
            if (!points)
                continue;
            const line = svg('polyline', { points, fill: 'none', stroke: color(isReferenceStage(stage) ? 'reference' : 'surface'), 'stroke-width': 1.4, 'vector-effect': 'non-scaling-stroke', 'data-surface': stage.id, 'data-outline': 'true', 'data-reference': String(isReferenceStage(stage)) });
            line.append(svg('title', {}, `${stage.id} · ${stage.name}`));
            this.surfaces.append(line);
            this.surfaces.append(svg('polyline', { points, fill: 'none', stroke: 'transparent', 'stroke-width': theme.graphics.pickPixels, 'vector-effect': 'non-scaling-stroke', 'pointer-events': 'stroke', 'data-surface': stage.id }));
            const [ix, iy] = this.axes();
            this.labels.append(svg('text', { x: stage.f.p[ix], y: -stage.f.p[iy], 'data-label': stage.id, 'data-surface': stage.id, fill: color('muted'), 'text-anchor': 'middle', 'font-family': theme.fonts.ui }, stage.id));
        }
        this.setPaths(this.frame.rays);
    }
    setPaths(paths: OpticalPath[], colorBy = this.pathStyle.colorBy, palette = this.pathStyle.palette, showLost = this.pathStyle.showLost): void {
        this.pathStyle = { colorBy, palette, showLost };
        this.rays.replaceChildren();
        if (!this.frame)
            return;
        this.frame.rays = paths;
        this.visiblePaths = paths.filter(path => showLost || isReceivedPath(path));
        const [ix, iy] = this.axes(), fields = this.frame.field_ids.length ? this.frame.field_ids : Array.from(new Set(paths.map(p => p.field_id))), domain = scientificColors().range(paths.map(p => p.wavelength_nm));
        for (const ray of this.visiblePaths) {
            const received = isReceivedPath(ray);
            const tint = received ? (colorBy === 'field' ? categoryColor(Math.max(0, fields.indexOf(ray.field_id)), fields.length, palette) : mappedColor(scientificColors().fraction(ray.wavelength_nm, domain), palette)) : color('lostRay');
            const d = ray.segments.map(s => `M${s.a_mm[ix]},${-s.a_mm[iy]}L${s.b_mm[ix]},${-s.b_mm[iy]}`).join('');
            this.rays.append(svg('path', { d, stroke: tint, 'stroke-width': 1, opacity: received ? theme.graphics.rayOpacity : theme.graphics.lostRayOpacity, fill: 'none', 'vector-effect': 'non-scaling-stroke', 'pointer-events': 'none', 'data-field': ray.field_id, 'data-received': String(received) }));
        }
    }
    setLabelMode(mode: 'all' | 'active' | 'none'): void {
        this.labelMode = mode;
        this.updateLabels();
    }
    private updateLabels(): void {
        this.labels.querySelectorAll<SVGElement>('[data-label]').forEach(t => {
            const id = t.dataset.label || '';
            const active = id === this.selection?.surfaceId || this.hovered.includes(id);
            t.setAttribute('fill', id === this.selection?.surfaceId ? color('selection') : this.hovered.includes(id) ? color('accent') : color('muted'));
            t.style.display = this.labelMode === 'none' ? 'none' : this.labelMode === 'active' && !active ? 'none' : '';
        });
    }
    highlight(selection: Selection | null, hover: string[] = []): void {
        this.selection = selection;
        this.hovered = hover;
        this.surfaces.querySelectorAll<SVGElement>('[data-outline]').forEach(p => { const id = p.dataset.surface; const selected = selection?.surfaceId === id; p.setAttribute('stroke', selected ? color('selection') : id && hover.includes(id) ? color('accent') : color(p.dataset.reference === 'true' ? 'reference' : 'surface')); p.setAttribute('stroke-width', selected ? '3' : '1.4'); p.classList.toggle('selected', selected); });
        this.updateLabels();
    }
    private candidates(x: number, y: number): string[] {
        const elements = document.elementsFromPoint(x, y).filter(e => this.svg.contains(e));
        const ids = Array.from(new Set(elements.map(e => (e as SVGElement).dataset?.surface).filter((id): id is string => !!id)));
        if (ids.length)
            return ids;
        return elements.flatMap(e => (e as SVGElement).dataset.bodySurfaces?.split('|') || []);
    }
    fit(selected = false): void {
        if (!this.frame)
            return;
        const [ix, iy] = this.axes();
        const focus = selected && this.selection;
        let loX = Infinity, loY = Infinity, hiX = -Infinity, hiY = -Infinity;
        for (const stage of this.frame.model.stages) {
            if (focus && (focus.surfaceId ? stage.id !== focus.surfaceId : stage.componentId !== focus.elementId))
                continue;
            for (const p of [...(!focus && isReferenceStage(stage) ? [] : this.curve(stage)), stage.f.p]) {
                loX = Math.min(loX, p[ix]);
                hiX = Math.max(hiX, p[ix]);
                loY = Math.min(loY, -p[iy]);
                hiY = Math.max(hiY, -p[iy]);
            }
        }
        if (!focus) {
            const p = this.frame.model.source;
            loX = Math.min(loX, p[ix]);
            hiX = Math.max(hiX, p[ix]);
            loY = Math.min(loY, -p[iy]);
            hiY = Math.max(hiY, -p[iy]);
            for (const path of this.visiblePaths)
                for (const segment of path.segments)
                    for (const point of [segment.a_mm, segment.b_mm]) {
                        loX = Math.min(loX, point[ix]);
                        hiX = Math.max(hiX, point[ix]);
                        loY = Math.min(loY, -point[iy]);
                        hiY = Math.max(hiY, -point[iy]);
                    }
        }
        if (!Number.isFinite(loX))
            return;
        const r = this.host.getBoundingClientRect();
        this.camera = { x: (loX + hiX) / 2, y: (loY + hiY) / 2, scale: Math.max((hiX - loX + 10) / Math.max(r.width - 100, 100), (hiY - loY + 10) / Math.max(r.height - 100, 100)) };
        this.initialized = true;
        this.viewport();
    }
    private viewport(): void {
        const r = this.host.getBoundingClientRect();
        if (r.width < 1 || r.height < 1)
            return;
        const u = Math.max(1e-8, this.camera.scale), w = r.width * u, h = r.height * u, x = this.camera.x - w / 2, y = this.camera.y - h / 2;
        this.svg.setAttribute('viewBox', `${x} ${y} ${w} ${h}`);
        this.svg.setAttribute('width', String(r.width));
        this.svg.setAttribute('height', String(r.height));
        for (const [key, value] of Object.entries({ x, y, width: w, height: h, fill: color('background') }))
            this.background.setAttribute(key, String(value));
        this.grid.replaceChildren();
        const target = u * 90, base = 10 ** Math.floor(Math.log10(target)), step = [1, 2, 5, 10].find(v => v * base >= target)! * base;
        for (let value = Math.floor(x / step) * step; value <= x + w; value += step) {
            this.grid.append(svg('line', { x1: value, x2: value, y1: y, y2: y + h, stroke: color('grid'), 'stroke-width': 1, 'vector-effect': 'non-scaling-stroke' }));
            this.grid.append(svg('text', { x: value, y: y + h - 8 * u, fill: color('faint'), 'font-size': 11 * u, 'font-family': theme.fonts.mono, 'text-anchor': 'middle' }, Number(value.toPrecision(5)).toString()));
        }
        for (let value = Math.floor(y / step) * step; value <= y + h; value += step) {
            this.grid.append(svg('line', { x1: x, x2: x + w, y1: value, y2: value, stroke: color('grid'), 'stroke-width': 1, 'vector-effect': 'non-scaling-stroke' }));
            this.grid.append(svg('text', { x: x + 5 * u, y: value, fill: color('faint'), 'font-size': 11 * u, 'font-family': theme.fonts.mono }, Number((-value).toPrecision(5)).toString()));
        }
        this.updateLabels();
        const visibleLabels: { el: SVGTextElement; sx: number; sy: number; halfW: number }[] = [];
        this.labels.querySelectorAll<SVGTextElement>('text').forEach(label => {
            label.setAttribute('font-size', String(11 * u));
            if (label.style.display === 'none')
                return;
            const lx = Number(label.getAttribute('x') || 0);
            const ly = Number(label.getAttribute('y') || 0);
            const txt = label.textContent || '';
            visibleLabels.push({ el: label, sx: (lx - x) / u, sy: (ly - y) / u, halfW: Math.max(18, txt.length * 3.8 + 6) });
        });
        visibleLabels.sort((a, b) => a.sx - b.sx || a.sy - b.sy);
        const tierEnds: { rightX: number; y: number }[][] = [];
        for (const item of visibleLabels) {
            let chosen = 0;
            while (chosen < 5) {
                const row = tierEnds[chosen] ??= [];
                const clash = row.some(prev => Math.abs(prev.y - item.sy) < 16 && (item.sx - item.halfW) < prev.rightX + 4);
                if (!clash) {
                    row.push({ rightX: item.sx + item.halfW, y: item.sy });
                    break;
                }
                chosen++;
            }
            item.el.setAttribute('dy', String(-(14 + chosen * 14) * u));
        }
        this.onViewport(u);
    }
    dispose(): void { this.cancelGesture(); this.resizeObserver.disconnect(); window.removeEventListener('blur', this.onBlur); }
}
