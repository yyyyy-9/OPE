/** Commands dispatch the same editor transactions and bindings. */
import type { Mode, JsonValue } from './physical-model.js';
export interface CommandHints {
    ids: string[];
    keys: string[];
    analyses: string[];
    types: string[];
}
export interface CommandActions {
    select: (id: string) => void;
    set: (key: string, value: JsonValue) => void;
    mode: (mode: Mode) => Promise<void>;
    run: (analysis?: string) => Promise<void>;
    add: (type: string) => void;
    undo: () => void;
    redo: () => void;
    save: () => Promise<void>;
    status: () => string;
    duplicate?: () => void;
    remove?: () => void;
    littrow?: () => Promise<string | void>;
    hints?: () => CommandHints;
}
export const commandHelp = 'select 面ID | set R=75 K=-1 A4=1e-8 X=0 Ry=5 | littrow | duplicate | delete | mode seq/ns | trace | analysis spot/fan/mtf/defocus/wavefront/psf/vignetting/scan/wave | add lens/interface/grating | undo | redo | save | status';
const VERBS = ['select', 'set', 'littrow', 'duplicate', 'delete', 'mode', 'trace', 'analysis', 'add', 'undo', 'redo', 'save', 'status', 'help'];
export class CommandController {
    private history: string[] = [];
    private cursor = 0;
    constructor(private actions: CommandActions) { }
    historyStep(delta: number, current: string): string {
        if (!this.history.length)
            return current;
        this.cursor = Math.max(0, Math.min(this.history.length, this.cursor + delta));
        return this.history[this.cursor] || '';
    }
    complete(line: string): string {
        const trimmed = line.trimStart();
        const parts = trimmed.split(/\s+/);
        if (parts.length <= 1 && !trimmed.endsWith(' ')) {
            const prefix = (parts[0] || '').toLowerCase();
            const match = VERBS.find(v => v.startsWith(prefix));
            return match ? match + ' ' : line;
        }
        const hints = this.actions.hints?.();
        if (!hints)
            return line;
        const cmd = parts[0].toLowerCase();
        const last = trimmed.endsWith(' ') ? '' : parts[parts.length - 1];
        const head = trimmed.endsWith(' ') ? trimmed : trimmed.slice(0, trimmed.length - last.length);
        const pick = (items: string[], suffix = '') => {
            const found = items.find(item => item.toLowerCase().startsWith(last.toLowerCase()));
            return found ? head + found + suffix : line;
        };
        if (cmd === 'select')
            return pick(hints.ids);
        if (cmd === 'analysis')
            return pick(hints.analyses);
        if (cmd === 'add')
            return pick(hints.types);
        if (cmd === 'mode')
            return pick(['seq', 'ns', 'sequential', 'nonsequential']);
        if (cmd === 'set' && !last.includes('='))
            return pick(hints.keys, '=');
        return line;
    }
    async execute(line: string): Promise<string> {
        const input = line.trim();
        if (!input)
            return '';
        this.history.push(input);
        this.cursor = this.history.length;
        const tokens = input.split(/\s+/), cmd = tokens.shift()!.toLowerCase();
        if (cmd === 'help' || cmd === '?')
            return commandHelp;
        if (cmd === 'select') {
            if (tokens.length !== 1)
                throw Error('select 面ID');
            this.actions.select(tokens[0]);
        }
        else if (cmd === 'set') {
            if (!tokens.length)
                throw Error('set R=75 A4=1e-8');
            for (const token of tokens) {
                const at = token.indexOf('=');
                if (at < 1)
                    throw Error('参数需要 key=value');
                const key = token.slice(0, at), raw = token.slice(at + 1);
                const value = raw === 'true' ? true : raw === 'false' ? false : Number.isFinite(Number(raw)) && raw !== '' ? Number(raw) : raw;
                this.actions.set(key, value);
            }
        }
        else if (cmd === 'mode') {
            const modes: Record<string, Mode> = { seq: 'sequential', ns: 'nonsequential', sequential: 'sequential', nonsequential: 'nonsequential' };
            if (!modes[tokens[0]])
                throw Error('mode seq 或 mode ns');
            await this.actions.mode(modes[tokens[0]]);
        }
        else if (cmd === 'trace')
            await this.actions.run('trace');
        else if (cmd === 'analysis')
            await this.actions.run(tokens[0]);
        else if (cmd === 'add') {
            if (!tokens[0])
                throw Error('add 器件类型');
            this.actions.add(tokens[0]);
        }
        else if (cmd === 'duplicate' || cmd === 'copy') {
            if (!this.actions.duplicate)
                throw Error('当前上下文不支持复制');
            this.actions.duplicate();
        }
        else if (cmd === 'delete' || cmd === 'rm') {
            if (!this.actions.remove)
                throw Error('当前上下文不支持删除');
            this.actions.remove();
        }
        else if (cmd === 'littrow') {
            if (!this.actions.littrow)
                throw Error('当前上下文不支持 Littrow 对准');
            const out = await this.actions.littrow();
            return out || '完成';
        }
        else if (cmd === 'undo')
            this.actions.undo();
        else if (cmd === 'redo')
            this.actions.redo();
        else if (cmd === 'save')
            await this.actions.save();
        else if (cmd === 'status')
            return this.actions.status();
        else
            throw Error('未知命令。输入 help 查看语法。');
        return '完成';
    }
}
