/** Mode-specific analyses of immutable, request-bound Python results. */
import { node, button, field, select, scalarInput, format, message } from './ui-elements.js';
import { plot, heatmap, type Series } from './charts.js';
import { color, categoryColor } from './theme.js';
import { object, number, unitScale, type OpticalModel, type OpticalTrace, type JsonObject, type JsonValue } from './physical-model.js';
import type { PerformanceResult, PerformanceItem } from './analysis-types.js';
import type { ScanResult, ScalarResult, InverseResult } from './contracts.js';
import { effectiveOptions, type Operation } from './execution.js';
import { fieldLabel } from './field-labels.js';
import executionSchema from '../python_backend/src/ope_optics/execution.schema.json' with { type: 'json' };
import { modelDetectors, resolveDetectorId, type DetectorChoice } from './detector-state.js';
const amplitudeAnalysis = { amplitudes: '接收面复振幅' };
export const sequentialAnalyses = { spot: '点列图', fan: '光扇图', wavefront: '波前 / OPD', mtf: 'MTF', defocus: '离焦 MTF', distortion: '畸变', curvature: '场曲 / 像散', vignetting: '有效瞳 / 渐晕', psf: 'PSF / 围圈能量', aberration: '波像差基函数诊断', compensation: '波前补偿', detector: '接收面落点', pixels: '像元信号', ...amplitudeAnalysis };
export const nonsequentialAnalyses = { detector: '接收面点列', pixels: '像元信号', ...amplitudeAnalysis, paths: '路径 / 分支', power: '功率预算', scan: '波长响应', wave: '标量复场传播' };
export interface AnalysisData {
    trace: OpticalTrace | null;
    performance: PerformanceResult | null;
    scan: ScanResult | null;
    wave: ScalarResult | null;
    compensation: InverseResult | null;
}
export interface AnalysisActions {
    edit: (label: string, action: (model: OpticalModel) => void) => void;
    run: (op: Operation) => void;
    route: (index: number) => void;
    applyPhase: () => void;
}
const namedOptions: Record<string, string> = { pupil_sampling: '瞳坐标约定', grid_size: '计算瞳网格', pupil_fraction: '瞳半径比例', fft_size: 'FFT 网格', fan_samples: '光扇每轴样本数', max_frequency_lp_mm: 'MTF 频率上限 / lp·mm⁻¹', mtf_frequency_lp_mm: '离焦 MTF 频率 / lp·mm⁻¹', defocus_span_mm: '离焦范围 ± / mm', defocus_samples: '离焦计算点数', max_iterations: '最大优化迭代', regularization: '相位正则权重', method: '优化算法', warm_start: '费马初值热启动', field_index: '目标视场', pupil_scope: '照明范围', actuator: '补偿方式', surface_id: '补偿面', zernike_terms: 'Zernike 项数', zernike_indexing: '编号约定', freeze_piston_tilt: '同时固定倾斜项', norm_radius_mm: '归一化半径 / mm' };
export class AnalysisView {
    private figureIndex = 0;
    bindFigures(): void { const figures = Array.from(this.host.querySelectorAll('svg')); this.figureIndex = Math.min(this.figureIndex, Math.max(0, figures.length - 1)); const select = (index: number) => { this.figureIndex = index; this.lastSvg = figures[index] || null; figures.forEach((svg, i) => svg.classList.toggle('figure-selected', i === index)); }; figures.forEach((svg, i) => { svg.tabIndex = 0; svg.style.cursor = 'pointer'; svg.setAttribute('title', '点击选择此图，再使用上方图片或复制按钮'); svg.onclick = () => select(i); svg.onfocus = () => select(i); }); select(this.figureIndex); }
    actuatorSurfaces: {id:string; label:string; kind:string}[] = [];
    stopOptions: Record<string, string> = {};
    kind = 'spot';
    fieldId = 'all';
    detectorId = '';
    private detectorModelId = '';
    mtfModel = 'diffraction';
    displayInterpolation: 'nearest' | 'linear' = 'linear';
    pixelView: 'auto' | '2d' | '1d' = 'auto';
    showAllAmplitudes = false;
    lastSvg: SVGSVGElement | null = null;
    private noteKeys = new Set<string>();
    private data: AnalysisData = { trace: null, performance: null, scan: null, wave: null, compensation: null };
    private model: OpticalModel | null = null;
    constructor(private host: HTMLElement, private optionsHost: HTMLElement, private actions: AnalysisActions) { }
    reconcileDetectors(model: OpticalModel): DetectorChoice[] {
        const choices = modelDetectors(model);
        if (this.detectorModelId && this.detectorModelId !== model.id)
            this.detectorId = '';
        this.detectorModelId = model.id;
        this.detectorId = resolveDetectorId(model, this.detectorId, choices);
        return choices;
    }
    operation(): Operation { return this.kind === 'scan' ? 'scan' : this.kind === 'wave' ? 'wave' : this.kind === 'compensation' ? 'compensate' : ['detector', 'pixels', 'amplitudes', 'paths', 'power'].includes(this.kind) ? 'trace' : 'performance'; }
    private traceJones(model: OpticalModel): number[][] {
        return (object(model.analysis.trace_options || {}).jones_uv ?? executionSchema.$defs.traceOptions.properties.jones_uv.examples[0]) as number[][];
    }
    options(model: OpticalModel, op: Operation): Record<string, unknown> {
        if (op === 'trace') {
            if (this.kind !== 'amplitudes') return effectiveOptions(op, { detail: 'display' });
            const settings = object(model.analysis.trace_options || {});
            this.reconcileDetectors(model);
            const isGridMode = ['coherent', 'field_trace', 'auto'].includes(String(settings.spatial_coherence));
            const camera = isGridMode && this.detectorId ? { detector_id: this.detectorId } : {};
            return effectiveOptions(op, { ...settings, detail: 'display', jones_uv: this.traceJones(model), ...camera });
        }
        if (op === 'scan') {
            this.reconcileDetectors(model);
            return effectiveOptions(op, this.detectorId ? { detector_id: this.detectorId } : {});
        }
        if (op === 'wave')
            return effectiveOptions(op, { stop_after: number(object(model.analysis.wave_options || {}).stop_after, Array.isArray(model.wave?.stages) ? model.wave.stages.length : 0) });
        if (op === 'performance')
            return effectiveOptions(op, model.analysis.performance_options as Record<string, unknown> || {});
        if (op === 'compensate') {
            const raw = model.analysis.compensate_options as Record<string, unknown> || {};
            return effectiveOptions(op, raw);
        }
        return effectiveOptions(op);
    }
    set(model: OpticalModel, data: AnalysisData): void {
        this.reconcileDetectors(model);
        this.model = model;
        this.data = data;
        const kinds = model.mode === 'sequential' ? sequentialAnalyses : nonsequentialAnalyses;
        if (!(this.kind in kinds))
            this.kind = model.mode === 'sequential' ? 'spot' : 'detector';
        this.render();
    }
    render(): void {
        this.host.replaceChildren();
        this.noteKeys.clear();
        this.lastSvg = null;
        if (!this.model)
            return;
        this.renderOptions();
        const data = this.data, operation = this.operation();
        if (operation === 'performance')
            this.performance(data.performance);
        else if (operation === 'trace')
            this.trace(data.trace);
        else if (operation === 'scan') {
            if (!data.scan) {
                message(this.host, '选择接收面并计算固定几何的波长响应。');
                return;
            }
            const s = data.scan.scan;
            this.chart([{ name: '输入谱', points: s.points.map(p => [p.delta_pm, p.input]), color: color('muted'), dashed: true }, { name: '输出响应', points: s.points.map(p => [p.delta_pm, p.output]), color: color('accent') }], '波长偏移 / pm', '相对权重');
            this.note(`FWHM = ${format(s.fwhm.value)} pm；${s.fwhm.reason}`);
            this.note(`接收面 ${s.detector_id}；${s.wavelength_samples} 个波长 × ${s.spatial_samples} 个空间样本。`);
        }
        else if (operation === 'wave') {
            if (!data.wave?.field) {
                message(this.host, this.model.wave ? '计算复场传播以查看当前输出平面。' : '当前模型没有复场输入。可载入标量衍射示例，或在分析设置中导入复场配置。');
                return;
            }
            const w = data.wave, g = w.grid, field = w.field!, intensity: number[][] = [], phase: number[][] = [];
            for (let y = 0; y < g.ny; y++) {
                intensity[y] = [];
                phase[y] = [];
                for (let x = 0; x < g.nx; x++) {
                    const i = y * g.nx + x;
                    intensity[y][x] = field.re[i] ** 2 + field.im[i] ** 2;
                    phase[y][x] = Math.atan2(field.im[i], field.re[i]);
                }
            }
            this.lastSvg = heatmap(this.host, intensity, '|U|² · 相对强度');
            heatmap(this.host, phase, '相位 / rad', 'phase');
            this.note(`平面 ${w.output_plane}；${g.nx}×${g.ny}，Δx=${format(g.dx_mm)} mm，Δy=${format(g.dy_mm)} mm。`);
            w.warnings.forEach(s => this.note(s, true));
        }
        else if (operation === 'compensate') {
            const r = data.compensation;
            if (!r) {
                message(this.host, '支持免 PyTorch 的费马牛顿重追（direct-newton，默认）、一步费马直算（direct-fermat）、单视场精确双向追迹（bidirectional）以及 PyTorch/SciPy 自动微分 L-BFGS 波前补偿。');
                return;
            }
            const conv = r.convergence;
            const optInfo = r.optimizer;
            const isConv = conv ? Boolean(conv.converged) : Boolean(r.converged);
            const reason = conv?.reason || optInfo?.termination || (isConv ? 'converged' : 'not_converged');
            const act = r.actuator;
            const fields = Array.isArray(r.fields) ? r.fields : [];
            const coeffCount = act?.zernike_terms ?? (Array.isArray(r.coeff_nm) ? r.coeff_nm.length : 0);
            if (act)
                this.note(`实际补偿对象：${act.mode === 'zernike_sag' ? '自由曲面面形' : '理想相位面'} · ${act.surface_id}（${coeffCount} 项 ${act.zernike_indexing || ''}，算法 ${r.method || ''}）`);
            this.note(`执行已结束；收敛判据 ${isConv ? '达到' : '未达到'}（${reason}）。`, !isConv);
            if (r.sampling) {
                this.note(`光阑 ${r.stop_id}（${r.stop_selection === 'declared' ? '指定' : '自动'}） · ${r.sampling.pupil_scope === 'full' ? '全瞳设计' : '实际照明'} · ${r.sampling.grid_size} × ${r.sampling.grid_size}`);
                this.note('下表以各次追迹的主光线落点为参考，样本数为采用数 / 瞳内总数。');
            }
            if (fields.length)
                this.table(['视场', '样本', '之前 RMS / nm', '之后 RMS / nm'], fields.map(f => [fieldLabel(this.model!, f.field_id), f.sampling ? f.sampling.used + ' / ' + f.sampling.requested : '—', format(f.before_rms_nm), format(f.after_rms_nm)]));
            if (Array.isArray(r.held_out) && r.held_out.length) {
                this.host.append(node('h3', '', '保留视场'));
                this.table(['视场', '之前 / nm', '之后 / nm'], r.held_out.map(f => [fieldLabel(this.model!, f.field_id), format(f.before_rms_nm), format(f.after_rms_nm)]));
            }
            if (r.bidirectional_metrics) {
                const bm = r.bidirectional_metrics;
                this.note(`固定目标点波前 RMS · ${format(bm.before_rms_nm)} → ${format(bm.after_rms_nm)} nm`);
                if (bm.after_image_plane_spot_rms_um != null && bm.after_closest_approach_rms_um != null)
                    this.note(`补偿后像面点列 RMS（相对目标点） ${format(bm.after_image_plane_spot_rms_um)} µm · 光线至目标点最短距离 RMS ${format(bm.after_closest_approach_rms_um)} µm`);
                this.note(`双向追迹（${fieldLabel(this.model!,bm.field_id)}）：逆向瞄准最大误差 ${format(bm.max_backward_aim_error_mm)} mm，Zernike 拟合残差 ${format(bm.basis_projection_rms_nm)} nm，广义斯涅尔梯度残差 ${format(bm.snell_gradient_rms_rad)} rad。`);
            }
            const iterText = optInfo ? `，实际迭代 ${optInfo.iterations}/${optInfo.iteration_limit}` : '';
            const stepText = typeof conv?.last_step_nm === 'number' && Number.isFinite(conv.last_step_nm) ? `，末步长 ${format(conv.last_step_nm)} nm` : '';
            this.note(`梯度最大值 ${format(r.gradient_max)}${stepText}${iterText}。`);
            const canApply = Boolean(r.compensated_model) || (Boolean(r.phase_surface) && Number.isInteger(r.phase_insert_index));
            if (canApply)
                this.host.append(button(act?.mode === 'zernike_sag' ? '将补偿面形写入模型' : '将补偿相位写入模型', this.actions.applyPhase));
        }
    }
    private chart(series: Series[], x: string, y: string, options: Parameters<typeof plot>[4] = {}, host = this.host): void { this.lastSvg = plot(host, series, x, y, options); }
    private note(text: string, warn = false): void {
        if (!text || this.noteKeys.has(text))
            return;
        this.noteKeys.add(text);
        this.host.append(node('p', warn ? 'warning' : 'note', text));
    }
    private table(headers: string[], rows: string[][]): void {
        const t = node('table', 'data-table'), head = node('tr');
        headers.forEach(h => head.append(node('th', '', h)));
        t.append(head);
        for (const values of rows) {
            const r = node('tr');
            values.forEach(v => r.append(node('td', '', v)));
            t.append(r);
        }
        this.host.append(t);
    }
    private performance(result: PerformanceResult | null): void {
        if (!result) {
            message(this.host, '点击“计算”建立统一的瞳面光线状态，再生成像质分析。');
            return;
        }
        const all = result.analyses, items = this.fieldId === 'all' ? all : all.filter(a => a.field_id === this.fieldId);
        if (!items.length) {
            message(this.host, '此视场没有可用结果。');
            return;
        }
        const wavelengths = Array.from(new Set(all.map(a => a.wavelength_nm)));
        const fields = Array.from(new Set(all.map(a => a.field_id)));
        const tint = (a: PerformanceItem) => categoryColor(wavelengths.indexOf(a.wavelength_nm), wavelengths.length);
        if (this.kind === 'spot') {
            for (const fieldId of Array.from(new Set(items.map(a => a.field_id)))) {
                const entries = items.filter(a => a.field_id === fieldId);
                this.host.append(node('h3', '', fieldLabel(this.model!, fieldId) + ' · 多色质心参考'));
                const weight = (a: PerformanceItem) => a.received_spectral_weight ?? a.wavelength_weight;
                const norm = entries.reduce((v, a) => v + weight(a), 0);
                if (!(norm > 0)) {
                    this.note('该视场没有正的接收谱权重。', true);
                    continue;
                }
                const center = [0, 1].map(axis => entries.reduce((v, a) => v + weight(a) * a.spot.centroid_mm[axis], 0) / norm);
                this.chart(entries.map(a => ({ name: `${format(a.wavelength_nm)} nm`, scatter: true, color: tint(a), points: a.spot_xy_mm.map(p => [p[0] - center[0], p[1] - center[1]]) })), 'X − 多色质心 / mm', 'Y − 多色质心 / mm', { symmetric: true, equalAspect: true });
                entries.forEach(a => this.note(`${format(a.wavelength_nm)} nm：RMS ${format(a.spot.rms_radius_mm * unitScale.mm_to_um)} µm，最大半径 ${format(a.spot.max_radius_mm * unitScale.mm_to_um)} µm；${a.spot.count} 样本。`));
            }
        }
        else if (this.kind === 'fan') {
            let maximum = 0;
            for (const item of items)
                for (const axis of ['tangential', 'sagittal'] as const)
                    for (const v of item.ray_fan[axis]?.aberration_um || [])
                        if (v !== null && Number.isFinite(v))
                            maximum = Math.max(maximum, Math.abs(v));
            const extent = maximum > 0 ? maximum * 1.08 : 1;
            for (const fieldId of Array.from(new Set(items.map(a => a.field_id)))) {
                const group = node('section', 'analysis-group');
                group.dataset.fieldGroup = fieldId;
                group.append(node('h3', '', fieldLabel(this.model!, fieldId)));
                const pair = node('div', 'ray-fan-pair');
                group.append(pair);
                this.host.append(group);
                for (const [axis, label, pupilLabel, errorLabel] of [['tangential', '子午光扇 T', '子午瞳坐标 P_T', '横向像差 E_T / µm'], ['sagittal', '弧矢光扇 S', '弧矢瞳坐标 P_S', '横向像差 E_S / µm']] as const) {
                    const panel = node('div', 'ray-fan-plot');
                    pair.append(panel);
                    panel.append(node('h4', '', label));
                    const curves: Series[] = [];
                    for (const a of items.filter(a => a.field_id === fieldId)) {
                        const fan = a.ray_fan[axis];
                        if (fan)
                            curves.push({ name: `${format(a.wavelength_nm)} nm`, color: tint(a), points: fan.pupil.map((p, i) => [p, fan.aberration_um[i]]) });
                        else
                            this.note(a.ray_fan.reason || '该视场无可用光扇。', true);
                    }
                    if (curves.length)
                        this.chart(curves, '归一化' + pupilLabel, errorLabel, { rangeX: [-1, 1], rangeY: [-extent, extent], zero: true }, panel);
                }
            }
            this.note(`每个视场独立显示，组内叠加各波长；全部光扇统一纵轴 ±${format(extent)} µm。`);
        }
        else if (this.kind === 'wavefront' || this.kind === 'vignetting') {
            for (const a of items) {
                const w = a.wavefront, n = w.grid_size, values = Array.from({ length: n }, () => Array(n).fill(NaN));
                for (let i = 0; i < w.grid_indices.length; i++) {
                    const at = w.grid_indices[i], y = Math.floor(at / n), x = at % n;
                    values[y][x] = this.kind === 'vignetting' ? (w.valid[i] ? 1 : 0) : (w.valid[i] ? w.opd_nm[i] : NaN);
                }
                this.host.append(node('h3', '', fieldLabel(this.model!, a.field_id) + ' · ' + format(a.wavelength_nm) + ' nm'));
                this.lastSvg = heatmap(this.host, values, this.kind === 'vignetting' ? '有效瞳掩模' : 'OPD / nm', this.kind === 'vignetting' ? 'viridis' : 'coolwarm', this.kind === 'wavefront', { interpolation: this.kind === 'wavefront' ? this.displayInterpolation : 'nearest' });
                this.note(this.kind === 'vignetting' ? `声明瞳覆盖率 ${format(a.pupil_coverage * 100)}%（面积取样，非绝对透过率）。` : `RMS ${format(w.rms_nm)} nm · PV ${format(w.pv_nm)} nm · 像方 NA ${format(a.image_na)}。`);
            }
            if (this.kind === 'wavefront')
                this.note(`计算网格 ${result.sampling.grid_size}×${result.sampling.grid_size}；${this.displayInterpolation === 'linear' ? '平滑着色仅作显示插值，保留原有效掩模' : '显示原始计算样本'}。RMS / PV 来自实际计算样本，仅去 piston。`);
        }
        else if (this.kind === 'mtf' || this.kind === 'defocus') {
            const curves: Series[] = [];
            for (const f of result.fields.filter(f => this.fieldId === 'all' || f.field_id === this.fieldId)) {
                if (this.kind === 'defocus' && this.mtfModel === 'diffraction' && f.through_focus.failures?.length) {
                    const failures = f.through_focus.failures;
                    const required = Math.max(...failures.map(e => e.required_grid_size || 0));
                    this.note(`${fieldLabel(this.model!, f.field_id)}：${failures.length} 个离焦位置采样不足，曲线保留缺口。${required ? `保持孔径，将瞳网格至少加密到 ${required}。` : failures[0].reason}`, true);
                }
                const c = categoryColor(fields.indexOf(f.field_id), fields.length);
                const values = this.kind === 'mtf' ? f.mtf : f.through_focus;
                const x = this.kind === 'mtf' ? f.mtf.frequency_lp_mm : f.through_focus.defocus_mm;
                for (const axis of ['tangential', 'sagittal'] as const) {
                    const key = this.mtfModel + '_' + axis;
                    const y = (values as unknown as Record<string, Array<number | null> | undefined>)[key];
                    if (y)
                        curves.push({ name: fieldLabel(this.model!, f.field_id) + ' ' + (axis === 'tangential' ? 'T' : 'S'), color: c, dashed: axis === 'sagittal', points: x.map((v, i) => [v, y[i]]) });
                    else
                        this.note(fieldLabel(this.model!, f.field_id) + '：当前采样或 NA 不满足标量瞳场 FFT 条件，可查看几何 MTF 或调整采样。', true);
                }
            }
            if (curves.length) {
                const frequency = result.fields[0].mtf.frequency_lp_mm;
                this.chart(curves, this.kind === 'mtf' ? '空间频率 / lp·mm⁻¹' : '像面离焦 Δz / mm', 'MTF', { rangeY: [0, 1], ...(this.kind === 'mtf' ? { rangeX: [0, frequency[frequency.length - 1] || 1] as [
                            number,
                            number
                        ] } : {}) });
            }
            this.note(this.mtfModel === 'diffraction' ? '由实际 OPD 和有效瞳作标量 FFT，各波长复 OTF 按谱权重相加；按所选瞳坐标取均匀振幅，并作局部像面映射。' : '由实际几何落点计算复 OTF，独立显示；未乘衍射极限曲线。');
            if (this.kind === 'defocus')
                this.note(`固定频率 ${result.fields[0]?.through_focus.frequency_lp_mm} lp/mm，+Z 为正离焦。`);
        }
        else if (this.kind === 'psf') {
            for (const a of items) {
                this.host.append(node('h3', '', fieldLabel(this.model!, a.field_id) + ' · ' + format(a.wavelength_nm) + ' nm'));
                const p = a.psf;
                if (p.available === false || !p.values) {
                    this.note(p.reason || '此状态无标量 PSF', true);
                    continue;
                }
                this.lastSvg = heatmap(this.host, p.values, '归一化 PSF 像元权重', 'viridis', false, { affine: p.image_basis });
                if (p.encircled_energy)
                    this.chart([{ name: '围圈能量', color: color('accent'), points: p.encircled_energy.radius_mm.map((r, i) => [r * unitScale.mm_to_um, p.encircled_energy!.fraction[i]]) }], '像面半径 / µm', '累计能量', { rangeY: [0, 1] });
            }
            this.note('标量瞳 FFT；每个波长独立的 PSF，像元权重归一化。');
        }
        else if (this.kind === 'curvature') {
            const first = wavelengths[0], entries = items.filter(a => a.wavelength_nm === first);
            this.chart((['tangential', 'sagittal'] as const).map((axis, i) => ({ name: i ? '弧矢 S' : '子午 T', color: color('accent'), dashed: !!i, points: entries.map(a => [a.field_curvature[axis] ?? NaN, Math.hypot(...a.chief_image_mm.slice(0, 2))]) })), '最佳近轴交点离焦 / mm', '主光线像高 / mm');
            this.note(`λ = ${format(first)} nm；主光线两侧 2% 瞳半径的近轴邻光线焦点；不等同离焦 MTF 最佳点。`);
        }
        else if (this.kind === 'distortion') {
            if (!result.distortion.points) {
                this.note(result.distortion.reason || '无可用畸变参考', true);
                return;
            }
            const p = result.distortion.points;
            this.chart([{ name: '相对一阶主光线参考', color: color('accent'), points: p.map(v => [Math.hypot(...v.reference_xy_mm), v.distortion_percent]) }], '参考像高 / mm', '畸变 / %');
            this.table(['视场', '实际像高 / mm', '畸变 / %'], p.map(v => [fieldLabel(this.model!, v.field_id), format(Math.hypot(...v.chief_xy_mm)), format(v.distortion_percent)]));
            this.note(`λ = ${format(result.distortion.wavelength_nm)} nm；${result.distortion.reference || ''}`);
        }
        else if (this.kind === 'aberration') {
            const s = result.seidel_basis;
            if (!s.available) {
                this.note(s.reason || '未建立像差基函数诊断', true);
                return;
            }
            this.table(['OPD 基函数', '拟合系数 / nm'], Object.entries(s.coefficients_nm || {}).map(([k, v]) => [({ spherical: '球差 ρ⁴', coma: '彗差 H·y·ρ²', astigmatism: '像散 H²·y²', field_curvature: '场曲 H²·ρ²' } as Record<string, string>)[k] || k, format(v)]));
            this.note(`拟合残差 RMS ${format(s.residual_rms_nm)} nm；秩 ${s.rank}/${s.columns}。`);
            this.note('这是全瞳波前基函数拟合诊断；经典逐面 Seidel 系数尚未实现，此表不可用于逐面贡献归因。', true);
        }
        result.failures.forEach(f => this.note(`${fieldLabel(this.model!, f.field_id)} · ${f.wavelength_nm} nm：${f.reason}`, true));
        this.note(`计算取样：${result.sampling.grid_size}×${result.sampling.grid_size} ${result.sampling.pupil_sampling === 'normalized_stop' ? '规范化 STOP 瞳' : '固定出瞳平面'}，半径 ${format(result.sampling.pupil_fraction * 100)}%；${result.sampling.fan_samples ? `光扇 ${result.sampling.fan_samples} 点/轴；` : ''}FFT ${result.sampling.fft_size}。`);
    }
    private trace(result: OpticalTrace | null): void {
        if (!result) {
            message(this.host, this.kind === 'amplitudes' ? '设置入射偏振后点击“追迹”，读取接收面逐路径的复振幅。' : '点击“追迹”获取真实传播路径、接收面落点和功率预算。');
            return;
        }
        const diag=result.source_diagnostics;
        if (diag && this.model!.illumination.extended && Array.isArray(diag.angular_sigma_mrad)) {
            const xy=(values:number[])=>values.map(v=>format(v,5)).join('，');
            this.note(`光源局部角分布 · ${diag.angle_sample_count} 个样本。平均角（${xy(diag.angular_mean_mrad)}）mrad，标准差（${xy(diag.angular_sigma_mrad)}）mrad。`+
                (typeof diag.power_w==='number'?` 入射总功率 ${format(diag.power_w)} W。`:' 功率已归一化。')+
                (diag.angular_truncated_fraction ? ` 角分布截断比例 ${format(100*diag.angular_truncated_fraction)}%。`:''));
        }
        const receiver = modelDetectors(this.model!).find(d => d.id === this.detectorId);
        const id = this.detectorId, stats = result.detectors.find(d => d.id === id), hits = result.hits.filter(h => h.detector_id === id);
        const fieldIds = Array.from(new Set(hits.map(h => h.field_id)));
        if (['detector', 'pixels', 'amplitudes'].includes(this.kind)) {
            if (!receiver) {
                this.note('当前模型没有启用的接收面。', true);
                return;
            }
            this.host.append(node('h3', '', `接收面：${receiver.name} · ${receiver.id}`));
            this.note(`有效尺寸 ${format(receiver.width_mm)} × ${format(receiver.height_mm)} mm；像元 ${receiver.pixels_x} × ${receiver.pixels_y}。`);
        }
        if (this.kind === 'detector') {
            const ranges = receiver && receiver.width_mm > 0 && receiver.height_mm > 0 ? { rangeX: [-receiver.width_mm / 2, receiver.width_mm / 2] as [
                    number,
                    number
                ], rangeY: [-receiver.height_mm / 2, receiver.height_mm / 2] as [
                    number,
                    number
                ] } : {};
            this.chart(fieldIds.map((f, i) => ({ name: `${receiver!.name} · ${fieldLabel(this.model!, f)}`, scatter: true, color: categoryColor(i, fieldIds.length), points: hits.filter(h => h.field_id === f).map(h => [h.u_mm, h.v_mm]) })), '接收面局部 u / mm', '接收面局部 v / mm', { equalAspect: true, ...ranges });
            this.lastSvg!.dataset.detectorId = id;
            if (typeof stats?.geometric_received_power_w==='number') this.note(`几何接收功率 ${format(stats.geometric_received_power_w)} W。`);
            this.note(`实际有效面命中 ${stats?.count || 0}；相对权重 ${format(stats?.weight)}；几何 RMS 半径 ${format(stats?.rms_radius_mm)} mm。`);
        }
        else if (this.kind === 'pixels') {
            const isArea = receiver!.pixels_x > 1 && receiver!.pixels_y > 1;
            const show2D = isArea && this.pixelView !== '1d';
            const show1D = !isArea || this.pixelView !== '2d';
            if (show2D) {
                const nx = Math.min(receiver!.pixels_x, 128), ny = Math.min(receiver!.pixels_y, 128);
                const grid = Array.from({ length: ny }, () => Array(nx).fill(0));
                for (const h of hits) {
                    const bx = Math.min(nx - 1, Math.max(0, Math.floor(h.pixel[0] * nx / receiver!.pixels_x)));
                    const by = Math.min(ny - 1, Math.max(0, Math.floor(h.pixel[1] * ny / receiver!.pixels_y)));
                    grid[by][bx] += h.weight;
                }
                const map = heatmap(this.host, grid, `${receiver!.name} · 二维像元相对功率 (${nx}×${ny}${nx < receiver!.pixels_x || ny < receiver!.pixels_y ? ' 聚合网格' : ''})`, 'viridis');
                map.dataset.detectorId = id;
                this.lastSvg = map;
            }
            if (show1D) {
                const axis = receiver!.pixels_x === 1 && receiver!.pixels_y > 1 ? 1 : 0;
                const axisName = axis === 0 ? 'u' : 'v', crossName = axis === 0 ? 'v' : 'u';
                const bins = new Map<number, number>();
                for (const h of hits)
                    bins.set(h.pixel[axis], (bins.get(h.pixel[axis]) || 0) + h.weight);
                this.chart([{ name: `${receiver!.name} · 沿 ${crossName} 累加`, color: color('accent'), points: [...bins].sort((a, b) => a[0] - b[0]) }], `${axisName} 像元编号`, '相对功率权重');
                this.lastSvg!.dataset.detectorId = id;
            }
            this.note(`命中像元数 ${stats?.pixels?.length ?? new Set(hits.map(h => h.pixel[0] + ',' + h.pixel[1])).size}；所有实际命中都参加累计，显示抽样不影响像元统计。`);
        }
        else if (this.kind === 'amplitudes') {
            const known = hits.filter(h => h.field);
            const phase = (re: number, im: number) => re || im ? format(Math.atan2(im, re) * 180 / Math.PI) : '—';
            const hitPower = (h: (typeof known)[number]) => h.field!.re.reduce((s, re, i) => s + re * re + h.field!.im[i] ** 2, 0);
            const axisPowers = [0, 1, 2].map(axis => known.reduce((s, h) => s + h.field!.re[axis] ** 2 + h.field!.im[axis] ** 2, 0));
            const totalPower = axisPowers.reduce((a, b) => a + b, 0);
            const contrasts = (result.interference || []).filter(row => row.detector_id === id);
            const isGridCoherent = (m?: string) => m === 'coherent' || m === 'field_trace' || m === 'auto';
            const reconstructed = contrasts.filter(row => isGridCoherent(row.spatial_coherence));
            this.note(`到达 ${hits.length} 条路径，${known.length} 条携带偏振复振幅。`);
            for (const sample of reconstructed) {
                if (!sample.pixel_power || !sample.valid_pixels || !receiver) continue;
                const mask = sample.valid_pixels;
                const values = sample.pixel_power.map((row, y) => row.map((v, x) => mask[y][x] ? v : NaN));
                const pitchU = receiver.width_mm / receiver.pixels_x, pitchV = receiver.height_mm / receiver.pixels_y;
                const opLabel = sample.channel_operators?.length ? ` [${sample.channel_operators[0].operator}]` : '';
                this.lastSvg = heatmap(this.host, values, `${format(sample.wavelength_nm, 7)} nm · 复场重建像元功率${opLabel}`, 'viridis', false, { raster: true, affine: [[pitchU, 0], [0, pitchV]] });
                this.lastSvg.dataset.detectorId = id;
            }
            if (known.length) {
                const summary = node('div', 'summary-grid');
                const chip = (label: string, val: string) => { const c = node('div', 'summary-chip'); c.append(node('span', 'muted', label), node('strong', '', val)); summary.append(c); };
                chip('各命中光线功率之和', format(totalPower, 6));
                if (totalPower > 0) {
                    chip('全局 |Ex|² 占比', `${format(axisPowers[0] / totalPower * 100, 4)}%`);
                    chip('全局 |Ey|² 占比', `${format(axisPowers[1] / totalPower * 100, 4)}%`);
                    chip('全局 |Ez|² 占比', `${format(axisPowers[2] / totalPower * 100, 4)}%`);
                }
                for (const sample of contrasts) {
                    const wavelength = `${format(sample.wavelength_nm, 7)} nm`;
                    chip(`${wavelength} · 叠加后接收功率`, format(sample.coherent_total_power, 6));
                    if (typeof sample.interference_received_power_w==='number') chip(`${wavelength} · 接收功率 / W`,format(sample.interference_received_power_w));
                    if (isGridCoherent(sample.spatial_coherence)) {
                        chip(`${wavelength} · 去除干涉项的接收功率`, format(sample.incoherent_total_power, 6));
                        chip(`${wavelength} · 照亮像元数`, String(sample.illuminated_pixels));
                    }
                    if (sample.fringe_visibility !== null)
                        chip(`${wavelength} · 照亮像元对比度`, format(sample.fringe_visibility, 5));
                }
                this.host.append(summary);
                if (reconstructed.length)
                    this.note(this.model!.illumination.extended ? '同一角模、视场和波长内的路径相干叠加。独立角模的接收功率按其权重合成。' : '同一视场和波长的各条路径在接收面重建复场后叠加。图中透明区域超出重建覆盖范围。');
                else if (contrasts.length)
                    this.note('同一发射样本的分支按复振幅叠加，独立发射样本累加功率。');
                if (!reconstructed.length && known.some(h => Math.abs(h.u_mm - known[0].u_mm) > 1e-6 || Math.abs(h.v_mm - known[0].v_mm) > 1e-6)) {
                    const dominantAxis = axisPowers.indexOf(Math.max(...axisPowers));
                    const axisName = ['X', 'Y', 'Z'][dominantAxis];
                    this.chart([{
                        name: `主分量 E_${axisName} 相位分布`,
                        scatter: true,
                        color: color('accent'),
                        points: known.map(h => [h.u_mm, Math.atan2(h.field!.im[dominantAxis], h.field!.re[dominantAxis]) * 180 / Math.PI]),
                    }], '接收面局部 u / mm', `E_${axisName} 相位 / °`, { rangeY: [-180, 180], zero: true });
                    this.lastSvg!.dataset.detectorId = id;
                }
            }
            const shown = this.showAllAmplitudes ? known : known.slice(0, 30);
            this.table(['路径', '波长 / nm', 'OPL / mm', '|E|²', 'φX / °', 'φY / °', 'φZ / °'], shown.map(h => [
                h.ray_id, format(h.wavelength_nm), format(h.opl_mm, 11), format(hitPower(h), 5), ...h.field!.re.map((re, axis) => phase(re, h.field!.im[axis]))
            ]));
            if (known.length > 30) {
                this.host.append(button(this.showAllAmplitudes ? `收起（仅显示前 30 / ${known.length} 条）` : `显示全部 ${known.length} 条复振幅`, () => {
                    this.showAllAmplitudes = !this.showAllAmplitudes;
                    this.render();
                    this.bindFigures();
                }));
            }
        }
        else if (this.kind === 'power') {
            this.table(['功率项', '相对权重'], Object.entries(result.budget).map(([k, v]) => [k, format(v)]));
            this.note(result.weight_convention);
            this.table(['样本 / 分支', '数量'], Object.entries(result.counts).map(([k, v]) => [k, String(v)]));
        }
        else if (this.kind === 'paths') {
            if (result.routes.length) {
                for (const [index, route] of result.routes.entries()) {
                    const card = node('div', 'field-card');
                    card.append(node('strong', '', `${route.label || route.id} → ${route.detector_id}`), node('small', '', `${route.count} 路径 · 权重 ${format(route.weight)}`), node('p', 'note', route.sequence.map(e => e.surface_id + ' / ' + e.interaction).join(' → ')), button('设为顺序传播路线', () => this.actions.route(index)));
                    this.host.append(card);
                }
            }
            else
                this.note('当前处方直接按表面顺序传播；没有多分支路径目录。');
            this.note(`实际 ${result.path_count} 条路径，布局展示 ${result.paths.length} 条。`);
            this.table(['路径', '结束状态', 'OPL / mm'], result.paths.slice(0, 30).map(p => [p.id, p.termination, p.opl_available ? format(p.opl_mm) : '未定义']));
        }
        result.warnings.forEach(s => this.note(s, true));
    }
    private renderOptions(): void {
        if (!this.model)
            return;
        const model = this.model, operation = this.operation(), host = this.optionsHost, top = host.parentElement!.scrollTop;
        host.replaceChildren();
        const edit = (label: string, f: (m: OpticalModel) => void) => this.actions.edit(label, f);
        if (operation === 'performance' || operation === 'compensate') {
            const rawOpt = model.analysis[operation + '_options'] as JsonObject || {};
            const opt = effectiveOptions(operation, rawOpt);
            const bidirectional = opt.method === 'bidirectional';
            const iterative = ['torch-lbfgs','scipy-lbfgs'].includes(String(opt.method));
            const definitions = executionSchema.$defs as unknown as Record<string, JsonValue>;
            const rules = object(object(definitions[executionSchema['x-operations'][operation]]).properties);
            for (const [key, value] of Object.entries(opt)) {
                if (operation === 'compensate' && (
                    (key === 'field_index' && !bidirectional) ||
                    (key === 'warm_start' && !iterative) ||
                    (key === 'max_iterations' && !iterative && opt.method !== 'direct-newton') ||
                    (key === 'regularization' && bidirectional) || key === 'basis'
                )) continue;
                const rule = object(rules[key]), allowed = Array.isArray(rule.enum) ? rule.enum : null;
                const commit = (v: JsonValue) => edit('分析设置', m => {
                    const next: Record<string, unknown> = { ...opt, [key]: v };
                    if (key === 'method' && v === 'bidirectional') {
                        if (next.actuator !== 'phase') next.surface_id = '';
                        next.actuator = 'phase';
                        const fields = Array.isArray(m.illumination.fields) ? m.illumination.fields.map(f => object(f)) : [];
                        if (!Number(fields[Number(next.field_index)]?.weight ?? 0))
                            next.field_index = Math.max(0, fields.findIndex(f => Number(f.weight ?? 1)>0));
                    }
                    if (key === 'actuator') {
                        next.surface_id = v === 'phase' ? '' : this.actuatorSurfaces.find(s => ['refract','mirror'].includes(s.kind))?.id || '';
                    }
                    if (operation === 'performance' && key === 'grid_size') {
                        const candidates = (object(rules.fft_size).enum as number[]).filter(n => n >= 2 * (Number(v) - 1));
                        if (Number(next.fft_size) < candidates[0])
                            next.fft_size = candidates[0];
                    }
                    m.analysis[operation + '_options'] = next as JsonObject;
                });
                if (key === 'field_index' || key === 'surface_id') {
                    const choices: Record<string,string> = {};
                    if (key === 'field_index') {
                        const fields = Array.isArray(model.illumination.fields) ? model.illumination.fields : [];
                        fields.forEach((row,i) => {
                            const f = object(row);
                            if (Number(f.weight ?? 1)>0) choices[String(i)] = fieldLabel(model,String(f.id));
                        });
                        if (!(String(value) in choices)) choices[String(value)] = '请选择有效视场';
                    } else {
                        const phase = opt.actuator === 'phase';
                        choices[''] = phase ? '自动选用相位面或在光阑附近插入' : '请选择折射面或反射面';
                        for (const s of this.actuatorSurfaces)
                            if (phase ? s.kind === 'phase' : ['refract','mirror'].includes(s.kind)) choices[s.id] = s.label;
                    }
                    const control = select(String(value), choices, v => commit(key==='field_index' ? Number(v) : v));
                    control.dataset.option = key;
                    host.append(field(namedOptions[key],control));
                    continue;
                }
                const labels: Record<string, string> = { illuminated: '实际照明', full: '全瞳设计（保留器件截光）', aimed_stop: '三维光阑瞄准', phase: '相位面', zernike_sag: '实体面形', fringe: 'Fringe', noll: 'Noll', osa: 'OSA', 'torch-lbfgs': 'PyTorch CPU / L-BFGS', 'scipy-lbfgs': 'SciPy + Autograd', 'direct-fermat': '费马一步直算（无 Torch）', 'direct-newton': '费马牛顿重追（无 Torch）', 'bidirectional': '双向正逆追迹（单场, 无 Torch）', exit_plane: '固定出瞳平面', normalized_stop: '平面 STOP 归一瞳' };
                const choices = allowed ? Object.fromEntries(allowed.map(v => [String(v), labels[String(v)] || (key === 'grid_size' || key === 'fft_size' ? `${v} × ${v}` : String(v))])) : null;
                const control = choices ? select(String(value), choices, v => commit(allowed!.find(item => String(item) === v)!)) : scalarInput(value as JsonValue, rule.type === 'boolean' ? 'boolean' : 'number', commit);
                if (key === 'actuator' && bidirectional) control.disabled = true;
                if (control instanceof HTMLInputElement) {
                    if (typeof rule.minimum === 'number')
                        control.min = String(rule.minimum);
                    if (typeof rule.maximum === 'number')
                        control.max = String(rule.maximum);
                    if (rule.type === 'integer')
                        control.step = '1';
                }
                control.dataset.option = key;
                host.append(field(namedOptions[key] || key, control));
            }
            host.append(field('STOP 面', select(String(model.analysis.stop_id || ''), { '': '自动查找限制孔径', ...this.stopOptions }, v => edit('STOP', m => m.analysis.stop_id = v))));
            if (this.kind === 'wavefront') {
                const display = select(this.displayInterpolation, { linear: '平滑着色', nearest: '原始计算样本' }, value => {
                    this.displayInterpolation = value as 'nearest' | 'linear';
                    this.render();
                    this.bindFigures();
                });
                display.dataset.displayInterpolation = 'true';
                host.append(field('波前显示', display), node('p', 'note', '计算网格改变实际样本；平滑着色仅插值显示，不改变 RMS / PV 或计算结果。'));
            }
        }
        else if (this.kind === 'pixels') {
            const viewMode = select(this.pixelView, { auto: '自动（面阵含二维热力图）', '2d': '仅二维像元热力图', '1d': '仅一维像元累加' }, value => {
                this.pixelView = value as 'auto' | '2d' | '1d';
                this.render();
                this.bindFigures();
            });
            viewMode.dataset.pixelView = 'true';
            host.append(field('像元显示', viewMode), node('p', 'note', '显示切换不修改光学输入或计算身份。'));
        }
        else if (this.kind === 'amplitudes') {
            const jones = this.traceJones(model);
            const mode = String(this.options(model, 'trace').spatial_coherence);
            const coherence = select(mode, {
                independent: '各发射样本独立',
                coherent: model.illumination.extended ? '各角模独立传播（光线管）' : '全孔径单模相干 (光线管)',
                field_trace: '统一场追迹 (跨焦散/ASR斜面)',
                auto: '自动混合场追迹',
            }, value =>
                edit('空间相干性', m => { m.analysis.trace_options = { ...object(m.analysis.trace_options || {}), spatial_coherence: value }; }));
            if (model.illumination.extended) {
                const ext=object(model.illumination.extended);
                if ((ext.sampler??'grid')!=='grid' || ext.angular==='rays') {
                    Array.from(coherence.options).filter(o=>o.value!=='independent').forEach(o=>o.disabled=true);
                    host.append(node('p','note',mode==='independent' ? '测量光线表和随机样本只提供独立发射样本。' : '当前光源与保存的空间相干设置不兼容，请选择“各发射样本独立”后追迹。'));
                }
            }
            coherence.dataset.option = 'spatial_coherence';
            host.append(field('空间相干性', coherence));
            const labels = ['u', 'v'];
            for (const [axis, pair] of jones.entries()) {
                for (const [part, label] of ['实部', '虚部'].entries()) {
                    const control = scalarInput(pair[part], 'number', v => edit('入射偏振', m => {
                        const next = jones.map(values => [...values]);
                        next[axis][part] = Number(v);
                        m.analysis.trace_options = { ...object(m.analysis.trace_options || {}), jones_uv: next };
                    }));
                    control.dataset.option = `jones-${axis}-${part}`;
                    host.append(field(`入射 ${labels[axis]} ${label}`, control));
                }
            }
            host.append(node('p', 'note', 'u、v 取光源局部横向轴。求解器把 Jones 向量归一化到发射功率。'));
        }
        else if (operation === 'scan') {
            for (const key of ['scan_span_pm', 'scan_samples', 'scan_samples_x', 'scan_samples_y', 'instrument_fwhm_pm'])
                host.append(field(({ scan_span_pm: '扫描范围 ± / pm', scan_samples: '波长点数', scan_samples_x: 'u 方向光线', scan_samples_y: 'v 方向光线', instrument_fwhm_pm: '仪器 FWHM / pm' } as Record<string, string>)[key], scalarInput(model.analysis[key], 'number', v => edit('扫描设置', m => m.analysis[key] = v))));
        }
        else if (operation === 'wave') {
            if (model.wave) {
                const stages = Array.isArray(model.wave.stages) ? model.wave.stages : [];
                host.append(field('查看平面', select(String(this.options(model, 'wave').stop_after), { '0': '输入面', ...Object.fromEntries(stages.map((s, i) => [String(i + 1), `${i + 1} · ${String(object(s).type)}`])) }, v => edit('复场平面', m => m.analysis.wave_options = { stop_after: Number(v) }))));
            }
            const area = node('textarea');
            area.value = JSON.stringify(model.wave || {}, null, 2);
            area.rows = 8;
            area.setAttribute('aria-label', '标量复场配置');
            host.append(node('p', 'note', '复场的坐标、取样、输入和传播阶段单独定义；普通功率光线不会自动变成相干场。'), area, button('应用复场配置', () => { const config = JSON.parse(area.value) as JsonObject; edit('复场配置', m => m.wave = config); }));
        }
        host.parentElement!.scrollTop = top;
    }
}
