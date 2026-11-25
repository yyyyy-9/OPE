/** Immutable run results are indexed by the entire effective request. */
import { requestKey, type Operation, type ExecutionRecord } from './execution.js';
import { physicalContract, clone, type OpticalModel } from './physical-model.js';
export interface ComputedResult {
    execution: ExecutionRecord;
}
function freeze<T>(value: T): T {
    if (value && typeof value === 'object') {
        Object.values(value).forEach(freeze);
        Object.freeze(value);
    }
    return value;
}
export class ResultStore {
    private results = new Map<string, ComputedResult>();
    get<T extends ComputedResult>(operation: Operation, model: OpticalModel, options: Record<string, unknown> = {}): T | null { return this.results.get(requestKey(operation, model, options)) as T || null; }
    put(operation: Operation, model: OpticalModel, options: Record<string, unknown>, result: ComputedResult): void {
        const key = requestKey(operation, model, options);
        if (requestKey(result.execution.request.operation, result.execution.request.document, result.execution.request.options) !== key)
            throw Error('结果与完整计算请求不一致');
        this.results.set(key, freeze(clone(result)));
        if (this.results.size > physicalContract.limits.result_cache)
            this.results.delete(this.results.keys().next().value!);
    }
    clear(): void { this.results.clear(); }
}
