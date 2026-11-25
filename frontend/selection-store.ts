/** Component/surface identity is independent of the current workspace and view. */
import type { Selection, SurfaceRow } from './physical-model.js';
export class SelectionStore {
    selected: Selection | null = null;
    hovered: string[] = [];
    onChange: (selection: Selection | null, reveal: boolean) => void = () => { };
    onHover: (ids: string[]) => void = () => { };
    choose(selection: Selection | null, reveal = true): void { this.selected = selection ? { ...selection } : null; this.onChange(this.selected, reveal); }
    surface(id: string, rows: SurfaceRow[], reveal = true): void {
        const row = rows.find(r => r.id === id);
        if (row)
            this.choose({ elementId: row.element_id, surfaceId: row.id }, reveal);
    }
    hover(ids: string[]): void {
        if (ids.join('\0') === this.hovered.join('\0'))
            return;
        this.hovered = ids;
        this.onHover(ids);
    }
    cycle(ids: string[], rows: SurfaceRow[]): void {
        if (!ids.length)
            return;
        const current = ids.indexOf(this.selected?.surfaceId || '');
        this.surface(ids[(current + 1) % ids.length], rows);
    }
    reconcile(elementIds: string[], rows: SurfaceRow[]): void {
        if (!this.selected || !elementIds.includes(this.selected.elementId))
            this.choose(rows[0] ? { elementId: rows[0].element_id, surfaceId: rows[0].id } : elementIds[0] ? { elementId: elementIds[0], surfaceId: null } : null, false);
        else if (this.selected.surfaceId && !rows.some(r => r.id === this.selected!.surfaceId))
            this.choose({ elementId: this.selected.elementId, surfaceId: rows.find(r => r.element_id === this.selected!.elementId)?.id || null }, false);
    }
}
