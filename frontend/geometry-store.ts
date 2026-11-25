/** Deduplicate geometry requests and reject responses for superseded documents. */
import { clone, modelIdentity, type OpticalModel, type ModelDescription } from './physical-model.js';

export class GeometryStore {
    private generation = 0;
    private pending: { key: string; promise: Promise<ModelDescription | null>; controller: AbortController } | null = null;
    private cached: { key: string; value: ModelDescription } | null = null;
    constructor(private fetch: (model: OpticalModel, signal: AbortSignal) => Promise<ModelDescription>) { }
    invalidate(): void {
        this.generation++;
        this.pending?.controller.abort();
        this.pending = null;
        this.cached = null;
    }
    request(model: OpticalModel): Promise<ModelDescription | null> {
        const key = modelIdentity(model);
        if (this.pending?.key === key) return this.pending.promise;
        if (this.cached?.key === key) return Promise.resolve(clone(this.cached.value));
        this.invalidate();
        const generation = this.generation, controller = new AbortController();
        const promise = this.fetch(clone(model), controller.signal).then(value => {
            if (generation !== this.generation) return null;
            this.cached = { key, value: clone(value) };
            return value;
        }).catch(error => {
            if (generation !== this.generation) return null;
            throw error;
        }).finally(() => { if (generation === this.generation) this.pending = null; });
        this.pending = { key, promise, controller };
        return promise;
    }
}
