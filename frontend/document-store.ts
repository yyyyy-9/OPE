/** Immutable project ownership, transactions, history and recoverable drafts. */
import { clone, validateModel, modelIdentity, type OpticalModel } from './physical-model.js';
import { physicalContract } from './physical-model.js';
import { protocol } from './execution.js';
import type { OpticalProject } from './model-types.js';
export type { OpticalProject };
export interface ProjectDraft {
    schema: 'ope-optical-project-draft-v1';
    project: OpticalProject;
    last_valid_project: OpticalProject | null;
    revision: number;
    saved_project?: OpticalProject | null;
}
export interface DocumentChange {
    kind: 'edit' | 'replace' | 'saved';
    label: string;
    revision: number;
}
const DRAFT_KEY = 'ope-optical-project-draft-v1';
const freeze = <T>(value: T): T => {
    if (value && typeof value === 'object') {
        Object.values(value).forEach(freeze);
        Object.freeze(value);
    }
    return value;
};
export function validateProject(raw: unknown): asserts raw is OpticalProject {
    protocol().validate(raw, 'OpticalProject');
    if (!raw || typeof raw !== 'object')
        throw Error('需要光学工程');
    const p = raw as OpticalProject;
    if (p.schema !== 'ope-optical-project-v1' || typeof p.name !== 'string' || !Array.isArray(p.models) || !p.models.length)
        throw Error('工程格式无效');
    const ids = new Set<string>();
    for (const model of p.models) {
        validateModel(model);
        if (ids.has(model.id))
            throw Error('模型 ID 重复');
        ids.add(model.id);
    }
    if (!ids.has(p.active_model_id))
        throw Error('当前模型不存在');
}
export const singleProject = (model: OpticalModel): OpticalProject => ({ schema: 'ope-optical-project-v1', name: model.name, active_model_id: model.id, models: [clone(model)] });
export class DocumentStore {
    private value: OpticalProject;
    private validValue: OpticalProject | null = null;
    private past: OpticalProject[] = [];
    private future: OpticalProject[] = [];
    private savedValue: OpticalProject | null;
    revision = 0;
    dirty = false;
    storageWarning = '';
    constructor(initial: OpticalProject, private storage: Pick<Storage, 'getItem' | 'setItem' | 'removeItem'> | null) { validateProject(initial); this.value = freeze(clone(initial)); this.savedValue = this.value; }
    get project(): OpticalProject { return this.value; }
    get model(): OpticalModel { return this.value.models.find(m => m.id === this.value.active_model_id)!; }
    get canUndo(): boolean { return this.past.length > 0; }
    get canRedo(): boolean { return this.future.length > 0; }
    get lastValid(): OpticalProject | null { return this.validValue; }
    subscribe: ((change: DocumentChange) => void) | null = null;
    transaction(label: string, action: (model: OpticalModel, project: OpticalProject) => void): boolean {
        const next = clone(this.value);
        const model = next.models.find(m => m.id === next.active_model_id)!;
        action(model, next);
        validateProject(next);
        if (JSON.stringify(next) === JSON.stringify(this.value))
            return false;
        this.past.push(this.value);
        if (this.past.length > physicalContract.limits.undo)
            this.past.shift();
        this.future = [];
        this.value = freeze(next);
        this.changed(label);
        return true;
    }
    private changed(label: string): void {
        this.revision++;
        this.dirty = this.savedValue === null || JSON.stringify(this.value) !== JSON.stringify(this.savedValue);
        this.persist();
        this.subscribe?.({ kind: 'edit', label, revision: this.revision });
    }
    undo(): void {
        if (!this.past.length)
            return;
        this.future.push(this.value);
        this.value = this.past.pop()!;
        this.changed('撤销');
    }
    redo(): void {
        if (!this.future.length)
            return;
        this.past.push(this.value);
        this.value = this.future.pop()!;
        this.changed('重做');
    }
    load(project: OpticalProject, draft?: ProjectDraft): void {
        validateProject(project);
        this.value = freeze(clone(project));
        this.past = [];
        this.future = [];
        this.validValue = null;
        this.savedValue = draft ? null : this.value;
        if (draft?.saved_project) {
            try { validateProject(draft.saved_project); this.savedValue = freeze(clone(draft.saved_project)); }
            catch { /* Older or damaged draft metadata must not discard the editable project. */ }
        }
        if (draft?.last_valid_project) {
            try {
                validateProject(draft.last_valid_project);
                this.validValue = freeze(clone(draft.last_valid_project));
            }
            catch { }
        }
        this.revision++;
        this.dirty = !!draft;
        this.persist();
        this.subscribe?.({ kind: 'replace', label: draft ? '恢复草稿' : '载入文件', revision: this.revision });
    }
    markValidated(identity: string): void {
        if (modelIdentity(this.model) !== identity)
            return;
        this.validValue = this.value;
        if (this.dirty)
            this.persist();
    }
    snapshot(): OpticalProject { return clone(this.value); }
    draft(): ProjectDraft { return { schema: 'ope-optical-project-draft-v1', project: clone(this.value), last_valid_project: this.validValue ? clone(this.validValue) : null, saved_project: this.savedValue ? clone(this.savedValue) : null, revision: this.revision }; }
    persist(): void {
        try {
            if (this.dirty) this.storage?.setItem(DRAFT_KEY, JSON.stringify(this.draft()));
            else this.storage?.removeItem(DRAFT_KEY);
            this.storageWarning = '';
        }
        catch {
            this.storageWarning = '浏览器草稿空间不足，请将编辑草稿保存到文件。';
        }
    }
    pending(): ProjectDraft | null {
        try {
            const raw = this.storage?.getItem(DRAFT_KEY);
            if (!raw)
                return null;
            const d = JSON.parse(raw);
            if (d.schema !== 'ope-optical-project-draft-v1')
                return null;
            validateProject(d.project);
            return d;
        }
        catch {
            return null;
        }
    }
    saved(revision: number): boolean {
        if (revision !== this.revision)
            return false;
        this.dirty = false;
        this.savedValue = this.value;
        try {
            this.storage?.removeItem(DRAFT_KEY);
        }
        catch { }
        this.subscribe?.({ kind: 'saved', label: '保存', revision: this.revision });
        return true;
    }
}
