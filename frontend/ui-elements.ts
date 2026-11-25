/** DOM construction and scalar editing only; no optical definitions here. */
import type { JsonValue } from './model-types.js';
export function node<K extends keyof HTMLElementTagNameMap>(tag: K, className = '', text?: string): HTMLElementTagNameMap[K] {
    const out = document.createElement(tag);
    if (className)
        out.className = className;
    if (text !== undefined)
        out.textContent = text;
    return out;
}
export function button(text: string, action: () => void, className = '', title = ''): HTMLButtonElement { const out = node('button', className, text); out.type = 'button'; out.title = title; out.onclick = action; return out; }
export function select(value: string, choices: Record<string, string>, change: (value: string) => void): HTMLSelectElement {
    const out = node('select');
    for (const [id, text] of Object.entries(choices))
        out.add(new Option(text, id));
    out.value = value;
    out.dataset.committedValue = out.value;
    out.onchange = () => { change(out.value); out.dataset.committedValue = out.value; };
    return out;
}
export function scalarInput(value: JsonValue | undefined, type: 'number' | 'text' | 'boolean' | 'array', change: (value: JsonValue) => void): HTMLInputElement {
    const input = node('input');
    input.type = type === 'boolean' ? 'checkbox' : type === 'number' ? 'number' : 'text';
    if (type === 'boolean')
        input.checked = !!value;
    else
        input.value = type === 'array' ? JSON.stringify(value) : String(value ?? '');
    if (type === 'number')
        input.step = 'any';
    input.dataset.committedValue = input.value;
    input.onchange = () => {
        try {
            let result: JsonValue = input.value;
            if (type === 'boolean')
                result = input.checked;
            else if (type === 'number') {
                if (!input.value.trim() || !Number.isFinite(Number(input.value)))
                    throw Error('需要有限数值');
                result = Number(input.value);
            }
            else if (type === 'array') {
                result = JSON.parse(input.value);
                if (!Array.isArray(result))
                    throw Error('需要数组');
            }
            change(result);
            input.dataset.committedValue = input.value;
            input.setCustomValidity('');
        }
        catch (error) {
            input.setCustomValidity((error as Error).message);
            input.reportValidity();
        }
    };
    return input;
}
export function field(label: string, control: HTMLElement, hint = ''): HTMLLabelElement {
    const out = node('label', 'property-field');
    if (!control.hasAttribute('aria-label'))
        control.setAttribute('aria-label', label);
    out.append(node('span', 'property-label', label), control);
    if (hint)
        out.append(node('small', 'muted', hint));
    return out;
}
export function section(title: string, open = true): {
    details: HTMLDetailsElement;
    body: HTMLDivElement;
} { const details = node('details', 'settings-section'); details.open = open; details.append(node('summary', '', title)); const body = node('div', 'settings-body'); details.append(body); return { details, body }; }
export function message(host: HTMLElement, text: string, kind = 'note'): void { host.replaceChildren(node('p', kind, text)); }
export function format(value: number | null | undefined, digits = 6): string { return typeof value === 'number' && Number.isFinite(value) ? Number(value.toPrecision(digits)).toString() : '—'; }
export function copyJson<T>(value: T): T { return JSON.parse(JSON.stringify(value)) as T; }
export function withScroll(host: HTMLElement, render: () => void): void { const top = host.scrollTop, left = host.scrollLeft; render(); host.scrollTop = top; host.scrollLeft = left; }
