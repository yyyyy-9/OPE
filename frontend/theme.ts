/** The only semantic UI/graphics color definitions. Scientific maps are shared. */
import tokens from './theme.json' with { type: 'json' };
export const theme = tokens;
export type ColorToken = keyof typeof tokens.colors;
export const color = (name: ColorToken): string => tokens.colors[name];
export function applyTheme(): void {
    const root = document.documentElement;
    root.style.colorScheme = 'dark';
    for (const [key, value] of Object.entries(tokens.colors))
        root.style.setProperty('--' + key.replace(/[A-Z]/g, c => '-' + c.toLowerCase()), value);
    root.style.setProperty('--ui-font', tokens.fonts.ui);
    root.style.setProperty('--mono-font', tokens.fonts.mono);
    root.style.setProperty('--left-width', tokens.layout.leftWidth + 'px');
    root.style.setProperty('--right-width', tokens.layout.rightWidth + 'px');
    root.style.setProperty('--dock-height', tokens.layout.dockHeight + 'px');
}
interface ScientificColors {
    rgb(t: number, palette?: string): number[];
    css(t: number, palette?: string): string;
    fraction(value: number, domain: number[]): number;
    range(values: number[]): number[];
}
export const scientificColors = (): ScientificColors => (globalThis as unknown as {
    OpticalColors: ScientificColors;
}).OpticalColors;
export const mappedColor = (t: number, palette = 'turbo'): string => scientificColors().css(theme.graphics.colorRange[0] + t * (theme.graphics.colorRange[1] - theme.graphics.colorRange[0]), palette);
export const categoryColor = (index: number, count: number, palette = 'turbo'): string => mappedColor(count <= 1 ? .5 : index / (count - 1), palette);
