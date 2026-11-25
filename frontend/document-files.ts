/** File lifecycle: actual save acknowledgement and deliberate document replacement. */
import type { DocumentStore } from './document-store.js';
import { object, type OpticalModel, type ModelDescription } from './physical-model.js';
import { saveNative, download, type FileHandle } from './file-io.js';

export class DocumentFiles {
    private handle: FileHandle | null = null;
    private saving: Promise<boolean> | null = null;
    private generation = 0;
    constructor(private current: () => DocumentStore | null, private status: (text: string) => void,
                private resolveGeometry?: (model: OpticalModel, active: boolean) => Promise<ModelDescription | null>) { }

    private async snapshot(store: DocumentStore, revision: number, generation: number): Promise<string> {
        const project = store.snapshot();
        for (const model of project.models) {
            const source = model.illumination;
            if (!this.resolveGeometry || source.field_type !== 'angle' || !Array.isArray(source.fields)) continue;
            const fields = source.fields.map(object);
            const imported = model.metadata.import_scope && typeof model.metadata.import_scope === 'object';
            if (!fields.some(f => f.pupil_aiming === 'stop' || (!f.pupil_aiming && imported))) continue;
            const solved = await this.resolveGeometry(model, model.id === project.active_model_id);
            if (!solved || solved.model.id !== model.id || !Array.isArray(solved.model.illumination.fields))
                throw Error('当前版本的入瞳状态尚未求出，请重新保存。');
            const solvedFields = solved.model.illumination.fields.map(object);
            for (const f of fields) {
                const actual = solvedFields.find(s => s.id === f.id);
                if (f.pupil_aiming === 'manual') continue;
                if (!actual || (f.pupil_aiming === 'stop' && actual.pupil_aiming !== 'stop'))
                    throw Error(`缺少视场 ${f.id} 的入瞳求解结果。`);
                if (actual.pupil_aiming !== 'stop') continue;
                f.pupil_aiming = 'stop';
                f.offset_mm = actual.offset_mm;
                if (actual.wavelength_offsets) f.wavelength_offsets = actual.wavelength_offsets;
                else delete f.wavelength_offsets;
            }
        }
        if (store.revision !== revision || this.generation !== generation || this.current() !== store)
            throw Error('求解入瞳期间工程已更改，请保存当前版本。');
        return JSON.stringify(project, null, 2);
    }
    reset(): void { this.handle = null; this.generation++; }
    save(as = false): Promise<boolean> {
        if (this.saving) return this.saving;
        this.saving = this.write(as).finally(() => { this.saving = null; });
        return this.saving;
    }
    private async write(as: boolean): Promise<boolean> {
        const store = this.current();
        if (!store) return false;
        const revision = store.revision, generation = this.generation;
        let snapshotError = false;
        const text = () => this.snapshot(store, revision, generation).catch(e => { snapshotError = true; throw e; });
        try {
            const saved = await saveNative(text, store.model.id + '.json', as ? null : this.handle);
            if (saved) {
                if (generation !== this.generation) return false;
                this.handle = saved;
                const current = store.saved(revision);
                this.status(current ? '已保存 ' + saved.name : '已保存先前版本；当前仍有新修改');
                return current;
            }
        }
        catch (error) {
            if ((error as Error).name === 'AbortError') return false;
            if (snapshotError) { this.status((error as Error).message); return false; }
            this.status('文件写入未完成，可改用 JSON 下载保存');
        }
        if (generation !== this.generation) return false;
        const box = document.getElementById('save-dialog') as HTMLDialogElement;
        const filename = document.getElementById('save-filename') as HTMLInputElement;
        const confirm = document.getElementById('save-confirm')!;
        const save = document.getElementById('save-download')!;
        filename.value = store.model.id + '.json';
        confirm.hidden = true;
        let downloadedRevision = -1, acknowledged = false;
        return new Promise<boolean>(resolve => {
            save.onclick = async () => {
                const currentRevision = store.revision;
                confirm.hidden = true;
                try {
                    const text = await this.snapshot(store, currentRevision, generation);
                    if (!box.open) return;
                    download(text, filename.value || store.model.id + '.json');
                    downloadedRevision = currentRevision;
                    confirm.hidden = false;
                } catch (error) { this.status((error as Error).message); }
            };
            confirm.onclick = () => {
                if (!store.saved(downloadedRevision)) { this.status('下载后有新修改，请重新下载后确认保存'); return; }
                acknowledged = true;
                this.status('已保存 ' + filename.value);
                box.close();
            };
            box.addEventListener('close', () => { save.onclick = null; confirm.onclick = null; resolve(acknowledged); }, { once: true });
            box.showModal();
        });
    }
    async allowReplace(): Promise<boolean> {
        if (!this.current()?.dirty) return true;
        const box = document.getElementById('replace-dialog') as HTMLDialogElement;
        const decision = await new Promise<string>(resolve => {
            box.returnValue = 'cancel';
            box.addEventListener('close', () => resolve(box.returnValue), { once: true });
            box.showModal();
        });
        if (decision === 'discard') return true;
        return decision === 'save' && await this.save();
    }
}
