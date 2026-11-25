/** Three.js interop is confined here. Geometry and ray states come from Python. */
import { isReceivedPath, isReferenceStage, type DisplayFrame, type DisplayStage, type Selection, type OpticalPath } from './physical-model.js';
import { color, theme, categoryColor, mappedColor, scientificColors } from './theme.js';
// Vendor r161 is shipped as a global build. Dynamic types stop at this boundary.
type ThreeObject = any;
export class Layout3D {
    private T = (globalThis as unknown as {
        THREE: ThreeObject;
    }).THREE;
    private renderer: ThreeObject;
    private camera: ThreeObject;
    private scene: ThreeObject;
    private orbit: ThreeObject;
    private geometry: ThreeObject;
    private rays: ThreeObject;
    private targets: ThreeObject[] = [];
    private labels = new Map<string, HTMLElement>();
    private labelLayer = document.createElement('div');
    private frame: DisplayFrame | null = null;
    private visiblePaths: OpticalPath[] = [];
    private pathStyle = { colorBy: 'field', palette: 'turbo', showLost: false };
    private selected: Selection | null = null;
    private hover: string[] = [];
    private labelMode: 'all' | 'active' | 'none' = 'all';
    private pending = false;
    private down: {
        pointerId: number;
        button: number;
        x: number;
        y: number;
        move: boolean;
        select: boolean;
        mode: 'pan' | 'rotate';
    } | null = null;
    private onBlur = () => this.cancelNavigation();
    private resizeObserver: ResizeObserver;
    onSelect: (surfaceIds: string[], elementId: string | null) => void = () => { };
    onHover: (ids: string[]) => void = () => { };
    constructor(private host: HTMLElement) {
        const T = this.T;
        this.scene = new T.Scene();
        this.scene.background = new T.Color(color('background'));
        this.camera = new T.PerspectiveCamera(40, 1, .01, 100000);
        this.camera.up.set(0, 1, 0);
        this.renderer = new T.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
        this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
        host.append(this.renderer.domElement);
        this.geometry = new T.Group();
        this.rays = new T.Group();
        this.scene.add(this.geometry, this.rays);
        this.scene.add(new T.AmbientLight(color('light'), 1.8));
        const light = new T.DirectionalLight(color('light'), 2);
        light.position.set(1, 2, 1);
        this.scene.add(light);
        this.orbit = this.makeOrbit();
        this.labelLayer.className = 'scene-label-layer';
        host.append(this.labelLayer);
        const canvas = this.renderer.domElement as HTMLCanvasElement;
        canvas.addEventListener('pointerdown', e => {
            if (e.pointerType === 'touch')
                return;
            if (e.button === 2) {
                e.preventDefault();
                e.stopImmediatePropagation();
                return;
            }
            if (e.button !== 0 && e.button !== 1)
                return;
            e.preventDefault();
            this.cancelNavigation();
            const modifier = e.shiftKey || e.ctrlKey || e.metaKey;
            this.down = { pointerId: e.pointerId, button: e.button, x: e.clientX, y: e.clientY, move: false, select: e.button === 0 && !modifier, mode: e.button === 1 || modifier ? 'pan' : 'rotate' };
        }, true);
        canvas.addEventListener('pointerup', e => {
            const down = this.down;
            this.down = null;
            delete this.host.dataset.gesture;
            if (down && e.pointerId === down.pointerId && down.select && !down.move && Math.hypot(e.clientX - down.x, e.clientY - down.y) < theme.interaction.dragThresholdPixels)
                this.pick(e, false);
        }, true);
        canvas.addEventListener('pointermove', e => {
            const down = this.down;
            if (down && e.pointerId === down.pointerId) {
                if (!(e.buttons & (down.button === 1 ? 4 : 1))) {
                    this.cancelNavigation();
                    return;
                }
                if (Math.hypot(e.clientX - down.x, e.clientY - down.y) > theme.interaction.dragThresholdPixels) {
                    down.move = true;
                    this.host.dataset.gesture = down.mode;
                }
            }
            else if (!e.buttons)
                this.pick(e, true);
        }, true);
        canvas.addEventListener('pointercancel', () => { this.down = null; delete this.host.dataset.gesture; this.onHover([]); }, true);
        canvas.addEventListener('lostpointercapture', () => this.cancelNavigation());
        canvas.addEventListener('pointerleave', () => {
            if (!this.down)
                this.onHover([]);
        });
        window.addEventListener('blur', this.onBlur);
        canvas.addEventListener('contextmenu', e => e.preventDefault());
        canvas.addEventListener('auxclick', e => e.preventDefault());
        canvas.addEventListener('wheel', e => e.stopPropagation(), { passive: true });
        canvas.addEventListener('webglcontextlost', e => { e.preventDefault(); host.dataset.graphicsStatus = '图形上下文暂时中断，计算数据仍保留'; });
        canvas.addEventListener('webglcontextrestored', () => { delete host.dataset.graphicsStatus; this.requestRender(); });
        this.resizeObserver = new ResizeObserver(() => this.resize());
        this.resizeObserver.observe(host);
        this.resize();
    }
    private makeOrbit(target?: ThreeObject): ThreeObject {
        const T = this.T, orbit = new T.OrbitControls(this.camera, this.renderer.domElement);
        orbit.enableDamping = false;
        orbit.screenSpacePanning = true;
        orbit.mouseButtons = { LEFT: T.MOUSE.ROTATE, MIDDLE: T.MOUSE.PAN, RIGHT: null };
        if (target)
            orbit.target.copy(target);
        orbit.addEventListener('change', () => this.requestRender());
        orbit.update();
        return orbit;
    }
    private cancelNavigation(): void {
        const previous = this.down;
        this.down = null;
        delete this.host.dataset.gesture;
        this.onHover([]);
        if (!previous)
            return;
        // OrbitControls keeps its own pointer state. Drop that state after blur
        // or unexpected capture loss without resetting the actual camera.
        const target = this.orbit.target.clone(), canvas = this.renderer.domElement as HTMLCanvasElement;
        this.orbit.dispose();
        if (canvas.hasPointerCapture(previous.pointerId))
            canvas.releasePointerCapture(previous.pointerId);
        this.orbit = this.makeOrbit(target);
    }
    private clear(group: ThreeObject): void {
        while (group.children.length) {
            const child = group.children.pop();
            child.parent = null;
            child.traverse((node: ThreeObject) => {
                node.geometry?.dispose();
                if (Array.isArray(node.material))
                    node.material.forEach((m: ThreeObject) => m.dispose());
                else
                    node.material?.dispose();
            });
        }
    }
    setFrame(frame: DisplayFrame, fit = false): void {
        this.frame = frame;
        this.visiblePaths = frame.rays.filter(path => this.pathStyle.showLost || isReceivedPath(path));
        this.clear(this.geometry);
        this.targets = [];
        this.labelLayer.replaceChildren();
        this.labels.clear();
        const T = this.T;
        for (const stage of frame.model.stages) {
            const mesh = stage.mesh;
            let vertices = mesh.triangles_mm || [];
            if (mesh.positions_mm && mesh.rings && mesh.segments) {
                vertices = [];
                const stride = mesh.segments + 1;
                for (let r = 1; r < mesh.rings; r++)
                    for (let j = 0; j < mesh.segments; j++) {
                        const a = (r - 1) * stride + j, b = r * stride + j;
                        vertices.push(mesh.positions_mm[a], mesh.positions_mm[b], mesh.positions_mm[b + 1], mesh.positions_mm[a], mesh.positions_mm[b + 1], mesh.positions_mm[a + 1]);
                    }
            }
            const reference = isReferenceStage(stage);
            // Recording planes are outlines, not glass disks. Their invisible
            // interiors must not intercept clicks intended for optical faces.
            if (!reference) {
                const geometry = new T.BufferGeometry();
                geometry.setAttribute('position', new T.Float32BufferAttribute(vertices.flat(), 3));
                geometry.computeVertexNormals();
                const material = new T.MeshStandardMaterial({ color: color('glass'), transparent: true, opacity: theme.graphics.surfaceOpacity, side: T.DoubleSide, depthWrite: false });
                const object = new T.Mesh(geometry, material);
                object.userData = { elementId: stage.componentId, surfaceId: stage.face === 'edge' ? null : stage.id, baseColor: 'glass', baseOpacity: theme.graphics.surfaceOpacity };
                this.geometry.add(object);
                this.targets.push(object);
            }
            const outlines = mesh.outlines_mm || (mesh.positions_mm && mesh.segments ? [mesh.positions_mm.slice(-mesh.segments - 1)] : []);
            for (const outline of outlines) {
                const g = new T.BufferGeometry().setFromPoints(outline.map(p => new T.Vector3(...p)));
                const baseColor = reference ? 'reference' : 'surface';
                const line = new T.Line(g, new T.LineBasicMaterial({ color: color(baseColor) }));
                line.userData = { elementId: stage.componentId, surfaceId: stage.face === 'edge' ? null : stage.id, baseColor };
                this.geometry.add(line);
                this.targets.push(line);
            }
            if (stage.face !== 'edge') {
                const label = document.createElement('button');
                label.className = 'scene-label';
                label.textContent = stage.name;
                label.dataset.surface = stage.id;
                label.title = stage.id;
                label.onmouseenter = () => this.onHover([stage.id]);
                label.onmouseleave = () => this.onHover([]);
                label.onclick = () => this.onSelect([stage.id], stage.componentId);
                this.labelLayer.append(label);
                this.labels.set(stage.id, label);
            }
        }
        for (const body of frame.model.bodies || []) {
            const g = new T.BufferGeometry();
            g.setAttribute('position', new T.Float32BufferAttribute(body.triangles_mm.flat(), 3));
            g.computeVertexNormals();
            const mesh = new T.Mesh(g, new T.MeshStandardMaterial({ color: color('glass'), opacity: theme.graphics.glassOpacity, transparent: true, side: T.DoubleSide, depthWrite: false }));
            mesh.userData = { elementId: null, surfaceId: null, bodySurfaces: [body.front_id, body.back_id], bodyId: body.id, baseColor: 'glass', baseOpacity: theme.graphics.glassOpacity };
            this.geometry.add(mesh);
            this.targets.push(mesh);
            for (const outline of body.outlines_mm || []) {
                const edgeGeometry = new T.BufferGeometry().setFromPoints(outline.map(p => new T.Vector3(...p)));
                const edge = new T.Line(edgeGeometry, new T.LineBasicMaterial({ color: color('glassEdge') }));
                edge.userData = { ...mesh.userData, baseColor: 'glassEdge' };
                this.geometry.add(edge);
                this.targets.push(edge);
            }
        }
        const bounds = this.sceneBounds();
        const center = bounds.getCenter(new T.Vector3()), extent = bounds.getSize(new T.Vector3()), size = extent.length() || 100;
        const grid = new T.GridHelper(Math.max(100, size * 1.2), 20, color('line'), color('grid'));
        grid.position.copy(center);
        grid.position.y = bounds.min.y - Math.max(5, extent.y * .2);
        grid.userData.noPick = true;
        this.geometry.add(grid);
        if (fit)
            this.fit();
        this.highlight(this.selected, this.hover);
        this.setPaths(frame.rays);
        this.requestRender();
    }
    setPaths(paths: OpticalPath[], colorBy = this.pathStyle.colorBy, palette = this.pathStyle.palette, showLost = this.pathStyle.showLost): void {
        this.pathStyle = { colorBy, palette, showLost };
        if (!this.frame)
            return;
        this.frame.rays = paths;
        this.visiblePaths = paths.filter(path => showLost || isReceivedPath(path));
        this.clear(this.rays);
        const T = this.T;
        const fields = this.frame.field_ids.length ? this.frame.field_ids : Array.from(new Set(paths.map(p => p.field_id)));
        const range = scientificColors().range(paths.map(p => p.wavelength_nm));
        const materials = new Map<string, ThreeObject>();
        for (const path of this.visiblePaths) {
            const received = isReceivedPath(path);
            const tint = received ? (colorBy === 'field' ? categoryColor(Math.max(0, fields.indexOf(path.field_id)), fields.length, palette) : mappedColor(scientificColors().fraction(path.wavelength_nm, range), palette)) : color('lostRay');
            const opacity = received ? theme.graphics.rayOpacity : theme.graphics.lostRayOpacity;
            const key = `${tint}:${opacity}`;
            let mat = materials.get(key);
            if (!mat) {
                mat = new T.LineBasicMaterial({ color: tint, transparent: true, opacity });
                materials.set(key, mat);
            }
            const positions = path.segments.flatMap(s => [...s.a_mm, ...s.b_mm]);
            const geometry = new T.BufferGeometry();
            geometry.setAttribute('position', new T.Float32BufferAttribute(positions, 3));
            const line = new T.LineSegments(geometry, mat);
            line.userData = { received, pathId: path.id };
            this.rays.add(line);
        }
        this.requestRender();
    }
    setLabelMode(mode: 'all' | 'active' | 'none'): void {
        this.labelMode = mode;
        this.requestRender();
    }
    highlight(selection: Selection | null, hover: string[] = []): void {
        this.selected = selection;
        this.hover = hover;
        for (const object of this.targets) {
            const id = object.userData.surfaceId;
            const active = selection?.surfaceId ? id === selection.surfaceId : object.userData.elementId === selection?.elementId;
            const tint = active ? color('selection') : hover.includes(id) ? color('accent') : color(object.userData.baseColor || (object.isMesh ? 'glass' : 'surface'));
            object.material.color.set(tint);
            if (object.isMesh)
                object.material.opacity = active ? theme.graphics.selectedOpacity : object.userData.baseOpacity ?? theme.graphics.surfaceOpacity;
        }
        for (const [id, label] of this.labels)
            label.classList.toggle('selected', id === selection?.surfaceId);
        this.requestRender();
    }
    private pick(event: PointerEvent, hover: boolean): void {
        const rect = this.renderer.domElement.getBoundingClientRect();
        if (!rect.width || !rect.height)
            return;
        const T = this.T, raycaster = new T.Raycaster();
        raycaster.params.Line.threshold = this.camera.position.distanceTo(this.orbit.target) / rect.height * theme.graphics.pickPixels;
        raycaster.setFromCamera(new T.Vector2((event.clientX - rect.left) / rect.width * 2 - 1, -(event.clientY - rect.top) / rect.height * 2 + 1), this.camera);
        const hits = raycaster.intersectObjects(this.targets, false);
        const direct = hits.map((hit: ThreeObject) => hit.object.userData.surfaceId).filter(Boolean);
        const ids = Array.from(new Set<string>(direct.length ? direct : hits.flatMap((hit: ThreeObject) => hit.object.userData.bodySurfaces || [])));
        if (hover)
            this.onHover(ids);
        else
            this.onSelect(ids, hits[0]?.object.userData.elementId || null);
    }
    private sceneBounds(selectedOnly = false): ThreeObject {
        const T = this.T, box = new T.Box3();
        if (!this.frame)
            return box;
        const chosen = selectedOnly && this.selected;
        for (const stage of this.frame.model.stages) {
            if (chosen && (chosen.surfaceId ? stage.id !== chosen.surfaceId : stage.componentId !== chosen.elementId))
                continue;
            box.expandByPoint(new T.Vector3(...stage.f.p));
            if (!chosen && isReferenceStage(stage))
                continue;
            for (const point of [...(stage.mesh.positions_mm || []), ...(stage.mesh.triangles_mm || []), ...(stage.mesh.outlines_mm || []).flat()])
                box.expandByPoint(new T.Vector3(...point));
        }
        if (!chosen) {
            box.expandByPoint(new T.Vector3(...this.frame.model.source));
            for (const path of this.visiblePaths)
                for (const segment of path.segments)
                    for (const point of [segment.a_mm, segment.b_mm])
                        box.expandByPoint(new T.Vector3(...point));
        }
        return box;
    }
    fit(selectedOnly = false): void {
        if (!this.frame)
            return;
        const T = this.T;
        let box = this.sceneBounds(selectedOnly);
        if (box.isEmpty())
            box = new T.Box3(new T.Vector3(-25, -25, -25), new T.Vector3(25, 25, 25));
        const center = box.getCenter(new T.Vector3()), distance = Math.max(10, box.getSize(new T.Vector3()).length());
        this.orbit.target.copy(center);
        this.camera.position.copy(center.clone().add(new T.Vector3(.9, .65, .9).multiplyScalar(distance)));
        this.camera.near = distance / 10000;
        this.camera.far = distance * 100;
        this.camera.updateProjectionMatrix();
        this.orbit.update();
        this.requestRender();
    }
    resize(): void {
        const r = this.host.getBoundingClientRect();
        if (r.width < 1 || r.height < 1)
            return;
        this.renderer.setSize(r.width, r.height, false);
        this.camera.aspect = r.width / r.height;
        this.camera.updateProjectionMatrix();
        this.requestRender();
    }
    requestRender(): void {
        if (this.pending)
            return;
        this.pending = true;
        requestAnimationFrame(() => {
            this.pending = false;
            this.renderer.render(this.scene, this.camera);
            if (this.frame) {
                const rect = this.host.getBoundingClientRect();
                for (const stage of this.frame.model.stages) {
                    const label = this.labels.get(stage.id);
                    if (!label)
                        continue;
                    const p = new this.T.Vector3(...stage.f.p).project(this.camera);
                    label.style.left = ((p.x + 1) * rect.width / 2) + 'px';
                    label.style.top = ((-p.y + 1) * rect.height / 2) + 'px';
                    const active = stage.id === this.selected?.surfaceId || this.hover.includes(stage.id);
                    label.hidden = p.z > 1 || p.z < -1 || this.labelMode === 'none' || (this.labelMode === 'active' && !active);
                }
            }
        });
    }
    canvas(): HTMLCanvasElement { return this.renderer.domElement; }
    dispose(): void { this.cancelNavigation(); this.resizeObserver.disconnect(); window.removeEventListener('blur', this.onBlur); this.orbit.dispose(); this.clear(this.geometry); this.clear(this.rays); this.renderer.dispose(); }
}
