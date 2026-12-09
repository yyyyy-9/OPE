/** Preserve active editing through model-driven redraws, without optical state copies. */
/** Choose a useful initial view from real coordinates, once when loading. */
export function initialProjection(points: readonly number[][]): string {
    const spans = [0, 1, 2].map(axis => {
        let lo = Infinity, hi = -Infinity;
        for (const p of points) {
            const v = p[axis];
            if (Number.isFinite(v)) {
                lo = Math.min(lo, v);
                hi = Math.max(hi, v);
            }
        }
        return Number.isFinite(lo) ? hi - lo : 0;
    });
    const planes: [
        string,
        number,
        number
    ][] = [['YZ', 1, 2], ['XZ', 0, 2], ['XY', 0, 1]];
    return planes.reduce((best, p) => spans[p[1]] ** 2 + spans[p[2]] ** 2 > spans[best[1]] ** 2 + spans[best[2]] ** 2 ? p : best)[0];
}
type Control = HTMLInputElement | HTMLSelectElement | HTMLTextAreaElement;
function controls(root: HTMLElement): Control[] { return Array.from(root.querySelectorAll<Control>('input,select,textarea')); }
function key(control: Control): string { return control.id || [control.tagName, control.dataset.surface, control.dataset.property, control.dataset.source, control.dataset.option, control.getAttribute('aria-label')].join('|'); }
export function keepEditing(roots: HTMLElement[], render: () => void): void {
    const active = document.activeElement as Control | null, root = roots.find(r => !!active && r.contains(active));
    const list = root ? controls(root) : [], index = active ? list.indexOf(active) : -1, context = root?.dataset.context;
    const snapshot = index >= 0 && active ? { key: key(active), value: active.value, uncommitted: active.dataset.committedValue !== undefined && active.value !== active.dataset.committedValue, start: active instanceof HTMLInputElement && ['text', 'search'].includes(active.type) || active instanceof HTMLTextAreaElement ? active.selectionStart : null, end: active instanceof HTMLInputElement && ['text', 'search'].includes(active.type) || active instanceof HTMLTextAreaElement ? active.selectionEnd : null } : null;
    render();
    if (!root || !snapshot || context !== root.dataset.context)
        return;
    const candidates = controls(root), same = candidates.filter(c => key(c) === snapshot.key), replacement = same.length === 1 ? same[0] : candidates[index];
    if (!replacement || key(replacement) !== snapshot.key)
        return;
    replacement.focus({ preventScroll: true });
    if (snapshot.uncommitted && !(replacement instanceof HTMLInputElement && replacement.type === 'checkbox'))
        replacement.value = snapshot.value;
    if (snapshot.start !== null && (replacement instanceof HTMLTextAreaElement || replacement instanceof HTMLInputElement))
        try {
            replacement.setSelectionRange(snapshot.start, snapshot.end);
        }
        catch { }
}
