/** View preferences have their own persistence and never dirty optical input. */
import { theme } from './theme.js';
type Pane = 'left' | 'right' | 'dock';
const variables: Record<Pane, string> = { left: '--left-width', right: '--right-width', dock: '--dock-height' };
const storageKey = 'ope-pane-layout-v1';
export function installPaneLayout(workspace: HTMLElement, storage: Pick<Storage, 'getItem' | 'setItem'>): void {
    const sizes = { left: theme.layout.leftWidth, right: theme.layout.rightWidth, dock: theme.layout.dockHeight };
    try {
        const saved = JSON.parse(storage.getItem(storageKey) || '{}');
        for (const key of Object.keys(sizes) as Pane[]) if (typeof saved[key] === 'number' && Number.isFinite(saved[key]) && saved[key] > 0) sizes[key] = saved[key];
    } catch { /* A browser preference must not prevent opening an optical model. */ }
    const apply = () => {
        const rect = workspace.getBoundingClientRect();
        for (const key of Object.keys(sizes) as Pane[]) {
            const minimum = key === 'left' ? theme.layout.minLeft : key === 'right' ? theme.layout.minRight : theme.layout.minDock;
            const maximum = key === 'dock' ? rect.height * theme.layout.maxDockFraction : rect.width * theme.layout.maxSideFraction;
            document.documentElement.style.setProperty(variables[key], Math.min(maximum, Math.max(minimum, sizes[key])) + 'px');
        }
    };
    apply();
    window.addEventListener('resize', apply);
    for (const handle of Array.from(document.querySelectorAll<HTMLElement>('[data-resize]'))) {
        handle.onpointerdown = event => {
            const key = handle.dataset.resize as Pane;
            if (!(key in sizes) || event.button !== 0) return;
            event.preventDefault();
            handle.setPointerCapture(event.pointerId);
            const move = (e: PointerEvent) => {
                const rect = workspace.getBoundingClientRect();
                sizes[key] = key === 'left' ? e.clientX - rect.left : key === 'right' ? rect.right - e.clientX : rect.bottom - e.clientY;
                apply();
            };
            const end = () => {
                handle.removeEventListener('pointermove', move);
                handle.removeEventListener('pointerup', end);
                handle.removeEventListener('pointercancel', end);
                handle.removeEventListener('lostpointercapture', end);
                window.removeEventListener('blur', end);
                if (handle.hasPointerCapture(event.pointerId)) handle.releasePointerCapture(event.pointerId);
                // Save the applied size, not an out-of-window pointer position.
                sizes[key] = parseFloat(document.documentElement.style.getPropertyValue(variables[key]));
                try { storage.setItem(storageKey, JSON.stringify(sizes)); } catch { }
            };
            handle.addEventListener('pointermove', move);
            handle.addEventListener('pointerup', end);
            handle.addEventListener('pointercancel', end);
            handle.addEventListener('lostpointercapture', end);
            window.addEventListener('blur', end);
        };
    }
}
