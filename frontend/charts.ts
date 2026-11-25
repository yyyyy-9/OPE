/** SVG plots consume numerical states; display interpolation never changes them. */
import { color, theme, categoryColor, scientificColors } from './theme.js';
import { format } from './ui-elements.js';
const NS = 'http://www.w3.org/2000/svg';
export function svg<K extends keyof SVGElementTagNameMap>(tag: K, attrs: Record<string, string | number> = {}, text?: string): SVGElementTagNameMap[K] {
    const n = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs))
        n.setAttribute(k, String(v));
    if (text !== undefined)
        n.textContent = text;
    return n;
}
export interface Series {
    name: string;
    points: Array<[
        number,
        number | null
    ]>;
    color?: string;
    dashed?: boolean;
    scatter?: boolean;
}
export interface PlotOptions {
    symmetric?: boolean;
    equalAspect?: boolean;
    /** Compatibility alias; use equalAspect for new XY figures. */
    unitBox?: boolean;
    zero?: boolean;
    rangeX?: [
        number,
        number
    ];
    rangeY?: [
        number,
        number
    ];
}
function domain(values: Iterable<number>, padding = .06): [
    number,
    number
] {
    let lo = Infinity, hi = -Infinity;
    for (const v of values)
        if (Number.isFinite(v)) {
            lo = Math.min(lo, v);
            hi = Math.max(hi, v);
        }
    if (!Number.isFinite(lo))
        return [0, 1];
    const pad = (hi - lo || Math.abs(hi) || 1) * padding;
    return [lo - pad, hi + pad];
}
function wrap(text: string, maxWidth: number, measure: (s: string) => number): string[] {
    const lines: string[] = [];
    let line = '';
    for (const char of Array.from(text)) {
        if (line && measure(line + char) > maxWidth) {
            lines.push(line);
            line = '';
        }
        line += char;
    }
    if (line)
        lines.push(line);
    return lines.length ? lines : [''];
}
let plotNumber = 0;
let readoutNode: HTMLDivElement | null = null;
function showReadout(event: PointerEvent, text: string): void {
    if (!readoutNode || !document.body.contains(readoutNode)) {
        readoutNode = document.createElement('div');
        readoutNode.id = 'ope-chart-tooltip';
        readoutNode.className = 'chart-readout';
        readoutNode.hidden = true;
        document.body.append(readoutNode);
    }
    readoutNode.textContent = text;
    readoutNode.hidden = false;
    const w = readoutNode.offsetWidth || 160;
    readoutNode.style.left = `${Math.max(8, Math.min(window.innerWidth - w - 10, event.clientX + 14))}px`;
    readoutNode.style.top = `${Math.max(8, event.clientY - 30)}px`;
}
function hideReadout(): void {
    if (readoutNode)
        readoutNode.hidden = true;
}
export function plot(host: HTMLElement, series: Series[], xLabel: string, yLabel: string, options: PlotOptions = {}): SVGSVGElement {
    const style = theme.charts, width = style.width, left = style.marginLeft, top = style.marginTop, availableWidth = width - left - style.marginRight;
    const all = series.flatMap(s => s.points.filter((p): p is [
        number,
        number
    ] => p[1] !== null && Number.isFinite(p[1]) && Number.isFinite(p[0])));
    let xd = options.rangeX || domain(all.map(p => p[0])), yd = options.rangeY || domain(all.map(p => p[1]));
    if (options.symmetric) {
        const radius = Math.max(Math.abs(xd[0]), Math.abs(xd[1]), Math.abs(yd[0]), Math.abs(yd[1]));
        xd = [-radius, radius];
        yd = [-radius, radius];
    }
    const equal = options.equalAspect || options.unitBox || false;
    const availableHeight = equal ? availableWidth : style.plotHeight;
    let w = availableWidth, h = availableHeight;
    if (equal) {
        const pixelsPerUnit = Math.min(availableWidth / (xd[1] - xd[0]), availableHeight / (yd[1] - yd[0]));
        w = pixelsPerUnit * (xd[1] - xd[0]);
        h = pixelsPerUnit * (yd[1] - yd[0]);
    }
    const plotLeft = left + (availableWidth - w) / 2, plotTop = top;
    const X = (v: number) => plotLeft + (v - xd[0]) / (xd[1] - xd[0]) * w;
    const Y = (v: number) => plotTop + h - (v - yd[0]) / (yd[1] - yd[0]) * h;
    const chart = svg('svg', { role: 'img', 'aria-label': xLabel + ' / ' + yLabel, preserveAspectRatio: 'xMidYMid meet', 'data-equal-aspect': String(equal), 'data-x-domain': JSON.stringify(xd), 'data-y-domain': JSON.stringify(yd) });
    chart.style.fontFamily = theme.fonts.ui;
    chart.style.fontSize = style.fontSize + 'px';
    const background = svg('rect', { width, fill: color('panel') });
    chart.append(background);
    const rect = { x: plotLeft, y: plotTop, width: w, height: h };
    chart.append(svg('rect', { ...rect, fill: 'none', stroke: color('line'), 'data-plot-frame': 'true' }));
    for (let i = 0; i <= style.tickCount; i++) {
        const x = xd[0] + i * (xd[1] - xd[0]) / style.tickCount;
        chart.append(svg('line', { x1: X(x), x2: X(x), y1: plotTop, y2: plotTop + h, stroke: color('grid') }), svg('text', { x: X(x), y: plotTop + h + 22, fill: color('muted'), 'text-anchor': 'middle' }, format(x, 4)));
    }
    const yIntervals = Math.min(style.tickCount, Math.floor(h / (style.fontSize * 2)));
    for (let i = 0; i <= yIntervals; i++) {
        const y = yIntervals ? yd[0] + i * (yd[1] - yd[0]) / yIntervals : (yd[0] + yd[1]) / 2;
        chart.append(svg('line', { x1: plotLeft, x2: plotLeft + w, y1: Y(y), y2: Y(y), stroke: color('grid') }), svg('text', { x: plotLeft - 9, y: Y(y) + 4, fill: color('muted'), 'text-anchor': 'end' }, format(y, 4)));
    }
    if (options.zero) {
        if (xd[0] <= 0 && xd[1] >= 0)
            chart.append(svg('line', { x1: X(0), x2: X(0), y1: plotTop, y2: plotTop + h, stroke: color('surface'), opacity: .5 }));
        if (yd[0] <= 0 && yd[1] >= 0)
            chart.append(svg('line', { x1: plotLeft, x2: plotLeft + w, y1: Y(0), y2: Y(0), stroke: color('surface'), opacity: .5 }));
    }
    const clipId = 'ope-plot-clip-' + ++plotNumber, defs = svg('defs'), clip = svg('clipPath', { id: clipId });
    clip.append(svg('rect', rect));
    defs.append(clip);
    chart.append(defs);
    const marks = svg('g', { 'clip-path': `url(#${clipId})`, 'data-series-layer': 'true' });
    chart.append(marks);
    for (const [sIndex, s] of series.entries()) {
        const tint = s.color || categoryColor(sIndex, series.length);
        let d = '', active = false;
        for (const [x, y] of s.points) {
            if (y === null || !Number.isFinite(y) || !Number.isFinite(x)) {
                active = false;
                continue;
            }
            if (s.scatter)
                marks.append(svg('circle', { cx: X(x), cy: Y(y), r: style.scatterRadius, fill: tint, opacity: .8 }));
            else {
                d += (active ? 'L' : 'M') + X(x) + ',' + Y(y);
                active = true;
            }
        }
        if (!s.scatter)
            marks.append(svg('path', { d, fill: 'none', stroke: tint, 'stroke-width': style.lineWidth, 'stroke-dasharray': s.dashed ? '6 4' : 'none' }));
    }
    const xTitle = top + h + 53;
    chart.append(svg('text', { x: plotLeft + w / 2, y: xTitle, fill: color('text'), 'text-anchor': 'middle' }, xLabel));
    chart.append(h < style.fontSize * 5 ?
        svg('text', { x: plotLeft, y: top - 5, fill: color('text'), 'text-anchor': 'start' }, yLabel) :
        svg('text', { transform: `translate(17 ${plotTop + h / 2}) rotate(-90)`, fill: color('text'), 'text-anchor': 'middle' }, yLabel));
    // Legends are part of the exported SVG and wrap before the viewBox edge.
    const ctx = document.createElement('canvas').getContext('2d');
    if (ctx)
        ctx.font = style.fontSize + 'px ' + theme.fonts.ui;
    const measure = (text: string) => ctx?.measureText(text).width ?? text.length * style.fontSize * .6;
    const legend = svg('g', { 'data-chart-legend': 'true' });
    chart.append(legend);
    const legendWidth = width - style.marginRight - left;
    let cursorX = left, cursorY = xTitle + style.legendLineHeight + 5, rowHeight = style.legendLineHeight;
    for (const [i, s] of series.entries()) {
        const lines = wrap(s.name, legendWidth - style.legendKeyWidth - style.legendGap, measure);
        const itemWidth = Math.max(...lines.map(measure)) + style.legendKeyWidth + style.legendGap;
        if (cursorX > left && cursorX + itemWidth > width - style.marginRight) {
            cursorX = left;
            cursorY += rowHeight;
            rowHeight = style.legendLineHeight;
        }
        const tint = s.color || categoryColor(i, series.length);
        legend.append(svg('line', { x1: cursorX, x2: cursorX + style.legendKeyWidth - 5, y1: cursorY - 4, y2: cursorY - 4, stroke: tint, 'stroke-width': style.lineWidth, 'stroke-dasharray': s.dashed ? '5 3' : 'none' }));
        lines.forEach((line, lineIndex) => legend.append(svg('text', { x: cursorX + style.legendKeyWidth, y: cursorY + lineIndex * style.legendLineHeight, fill: color('muted') }, line)));
        rowHeight = Math.max(rowHeight, lines.length * style.legendLineHeight);
        cursorX += itemWidth;
    }
    const height = (series.length ? cursorY + rowHeight : xTitle) + 12;
    chart.setAttribute('viewBox', `0 0 ${width} ${height}`);
    chart.setAttribute('width', String(width));
    chart.setAttribute('height', String(height));
    background.setAttribute('height', String(height));
    chart.addEventListener('pointermove', event => {
        const ctm = chart.getScreenCTM();
        if (!ctm || w <= 0 || h <= 0)
            return;
        const pt = new DOMPoint(event.clientX, event.clientY).matrixTransform(ctm.inverse());
        if (pt.x < plotLeft || pt.x > plotLeft + w || pt.y < plotTop || pt.y > plotTop + h) {
            hideReadout();
            return;
        }
        let best: { name: string; x: number; y: number; d: number } | null = null;
        for (const s of series) {
            for (const [px, py] of s.points) {
                if (py === null || !Number.isFinite(px) || !Number.isFinite(py))
                    continue;
                const d = Math.hypot(X(px) - pt.x, Y(py) - pt.y);
                if (d <= 16 && (!best || d < best.d))
                    best = { name: s.name, x: px, y: py, d };
            }
        }
        if (best) {
            showReadout(event, `${best.name} · (${format(best.x, 5)}, ${format(best.y, 5)})`);
        }
        else {
            const vx = xd[0] + (pt.x - plotLeft) / w * (xd[1] - xd[0]);
            const vy = yd[0] + (plotTop + h - pt.y) / h * (yd[1] - yd[0]);
            showReadout(event, `(${format(vx, 5)}, ${format(vy, 5)})`);
        }
    });
    chart.addEventListener('pointerleave', hideReadout);
    host.append(chart);
    return chart;
}
export interface HeatmapOptions {
    interpolation?: 'nearest' | 'linear';
    raster?: boolean;
    /** Physical XY = affine @ input grid uv, for equally spaced grid axes. */
    affine?: number[][];
}
function fieldTransform(matrix: number[][], rows: number, cols: number, left: number, top: number, size: number): string {
    if (matrix.length !== 2 || matrix.some(row => row.length !== 2 || row.some(v => !Number.isFinite(v))))
        throw Error('图像基底需要有限的 2×2 矩阵');
    const [[xx, xy], [yx, yy]] = matrix;
    if (xx * yy - xy * yx === 0)
        throw Error('图像基底不能为奇异矩阵');
    const span = Math.max(Math.abs(xx) * cols + Math.abs(xy) * rows, Math.abs(yx) * cols + Math.abs(yy) * rows);
    if (!Number.isFinite(span) || span <= 0)
        throw Error('图像基底超出可显示的有限范围');
    // Input rows grow toward physical +v, while SVG Y grows downward. One
    // common scale preserves physical XY lengths after the affine mapping.
    const a = xx * cols / span, b = -yx * cols / span, c = -xy * rows / span, d = yy * rows / span;
    const cx = left + size / 2, cy = top + size / 2;
    return `matrix(${a} ${b} ${c} ${d} ${cx - a * cx - c * cy} ${cy - b * cx - d * cy})`;
}
function rasterImage(values: number[][], lo: number, hi: number, palette: string, linear: boolean): string {
    const rows = values.length, cols = values[0]?.length || 0, pixels = theme.charts.rasterPixels;
    const canvas = document.createElement('canvas');
    canvas.width = linear ? pixels : cols;
    canvas.height = linear ? pixels : rows;
    const ctx = canvas.getContext('2d');
    if (!ctx)
        throw Error('Canvas2D is required to draw the display field');
    const image = ctx.createImageData(canvas.width, canvas.height), colors = scientificColors();
    const paletteSize = 1024, lookup = Array.from({ length: paletteSize }, (_, i) => colors.rgb(i / (paletteSize - 1), palette).map(v => Math.round(v * 255)));
    for (let y = 0; y < canvas.height; y++)
        for (let x = 0; x < canvas.width; x++) {
            const fx = Math.min(cols - 1, Math.max(0, (x + .5) * cols / canvas.width - .5));
            const fy = Math.min(rows - 1, Math.max(0, (canvas.height - y - .5) * rows / canvas.height - .5));
            const nearest = values[Math.round(fy)]?.[Math.round(fx)];
            // Invalid original samples remain transparent, including holes and clipping.
            if (!Number.isFinite(nearest))
                continue;
            const x0 = Math.floor(fx), y0 = Math.floor(fy), x1 = Math.min(cols - 1, x0 + 1), y1 = Math.min(rows - 1, y0 + 1);
            const a = values[y0][x0], b = values[y0][x1], c = values[y1][x0], d = values[y1][x1];
            let value = nearest;
            if (linear && [a, b, c, d].every(Number.isFinite)) {
                const tx = fx - x0, ty = fy - y0;
                value = (a * (1 - tx) + b * tx) * (1 - ty) + (c * (1 - tx) + d * tx) * ty;
            }
            const t = colors.fraction(value, [lo, hi]);
            const rgb = lookup[Math.min(paletteSize - 1, Math.max(0, Math.round(t * (paletteSize - 1))))];
            const at = (y * canvas.width + x) * 4;
            image.data[at] = rgb[0];
            image.data[at + 1] = rgb[1];
            image.data[at + 2] = rgb[2];
            image.data[at + 3] = 255;
        }
    ctx.putImageData(image, 0, 0);
    return canvas.toDataURL('image/png');
}
export function heatmap(host: HTMLElement, values: number[][], title: string, palette = 'viridis', symmetric = false, options: HeatmapOptions = {}): SVGSVGElement {
    const rows = values.length, cols = values[0]?.length || 0;
    const data = function* () {
        for (const row of values)
            for (const value of row)
                yield value;
    };
    let [lo, hi] = domain(data(), 0);
    if (symmetric) {
        hi = Math.max(Math.abs(lo), Math.abs(hi));
        lo = -hi;
    }
    const interpolation = options.interpolation || 'nearest';
    const out = svg('svg', { viewBox: '0 0 400 430', width: 400, height: 430, role: 'img', 'aria-label': title, preserveAspectRatio: 'xMidYMid meet', 'data-source-rows': rows, 'data-source-cols': cols, 'data-interpolation': interpolation });
    out.style.fontFamily = theme.fonts.ui;
    out.style.fontSize = theme.charts.fontSize + 'px';
    out.append(svg('rect', { width: 400, height: 430, fill: color('panel') }));
    const size = 320, left = 40, top = 15;
    let content: SVGSVGElement | SVGGElement = out;
    if (rows && cols && options.affine) {
        content = svg('g', { transform: fieldTransform(options.affine, rows, cols, left, top, size), 'data-field-affine': JSON.stringify(options.affine) });
        out.append(content);
    }
    if (rows && cols && (interpolation === 'linear' || options.raster)) {
        content.append(svg('image', { x: left, y: top, width: size, height: size, href: rasterImage(values, lo, hi, palette, interpolation === 'linear'), preserveAspectRatio: 'none', style: interpolation === 'nearest' ? 'image-rendering:pixelated' : '', 'data-field-image': 'true' }));
    }
    else {
        for (let y = 0; y < rows; y++)
            for (let x = 0; x < cols; x++) {
                const v = values[y][x];
                if (!Number.isFinite(v))
                    continue;
                content.append(svg('rect', { x: left + x * size / cols, y: top + (rows - 1 - y) * size / rows, width: size / cols + (options.affine ? 0 : .2), height: size / rows + (options.affine ? 0 : .2), fill: scientificColors().css(scientificColors().fraction(v, [lo, hi]), palette), 'data-field-cell': `${x},${y}` }));
            }
    }
    for (let i = 0; i < 100; i++)
        out.append(svg('rect', { x: 40 + i * 3.2, y: 355, width: 3.3, height: 12, fill: scientificColors().css(i / 99, palette) }));
    out.append(svg('text', { x: 40, y: 389, fill: color('muted') }, format(lo, 4)), svg('text', { x: 360, y: 389, fill: color('muted'), 'text-anchor': 'end' }, format(hi, 4)), svg('text', { x: 200, y: 412, fill: color('text'), 'text-anchor': 'middle' }, title));
    out.addEventListener('pointermove', event => {
        const ctm = (content as SVGGraphicsElement).getScreenCTM();
        if (!ctm || !rows || !cols)
            return;
        const pt = new DOMPoint(event.clientX, event.clientY).matrixTransform(ctm.inverse());
        if (pt.x < left || pt.x >= left + size || pt.y < top || pt.y >= top + size) {
            hideReadout();
            return;
        }
        const col = Math.min(cols - 1, Math.max(0, Math.floor((pt.x - left) / size * cols)));
        const row = Math.min(rows - 1, Math.max(0, rows - 1 - Math.floor((pt.y - top) / size * rows)));
        const val = values[row]?.[col];
        if (Number.isFinite(val))
            showReadout(event, `[${col}, ${row}] · ${format(val, 5)}`);
        else
            hideReadout();
    });
    out.addEventListener('pointerleave', hideReadout);
    host.append(out);
    return out;
}
