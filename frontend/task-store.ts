import type { Progress } from './contracts.js';
import type { ComputedResult } from './result-store.js';
import { api } from './client.js';
import { protocol } from './execution.js';
type Transport = <T>(path: string, init?: RequestInit) => Promise<T>;
interface TaskJob<T> {
    id: string;
    revision?: number;
    request_sha256?: string;
    state: 'queued' | 'running' | 'completed' | 'failed' | 'cancelled';
    progress?: Progress;
    result?: T;
    error?: {
        message: string;
    };
}
export class TaskStore {
    revision = 0;
    busy = false;
    jobId: string | null = null;
    private generation = 0;
    private abort: AbortController | null = null;
    constructor(private update: (message: string, progress?: Progress) => void, private transport: Transport = api) { }
    invalidate(): void { this.revision++; this.cancel(); }
    cancel(): void {
        this.generation++;
        this.abort?.abort();
        this.abort = null;
        if (this.jobId)
            void this.transport('jobs/' + this.jobId, { method: 'DELETE' }).catch(() => { });
        this.jobId = null;
        this.busy = false;
    }
    async run<T extends ComputedResult = ComputedResult>(operation: import('./execution.js').Operation, document: unknown, options?: Record<string, unknown>): Promise<T | null> {
        this.cancel();
        const token = this.generation, revision = this.revision, controller = new AbortController();
        this.abort = controller;
        this.busy = true;
        const current = (): boolean => token === this.generation && revision === this.revision && !controller.signal.aborted;
        try {
            const descriptor = protocol().request(operation, document, options), expected = await protocol().digest(descriptor);
            document = descriptor.document;
            options = descriptor.options;
            if (!current())
                return null;
            // Keep POST alive until it returns an id, so a late accepted job can be deleted.
            const job = await this.transport<TaskJob<T>>('jobs', { method: 'POST', headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ operation, document, options, revision }) });
            if (!current()) {
                void this.transport('jobs/' + job.id, { method: 'DELETE' }).catch(() => { });
                return null;
            }
            this.jobId = job.id;
            while (current()) {
                const state = await this.transport<TaskJob<T>>('jobs/' + job.id, { signal: controller.signal });
                if (!current())
                    return null;
                if (state.id !== job.id || (state.revision !== undefined && state.revision !== revision))
                    throw Error('任务结果与当前输入版本不一致');
                if (state.request_sha256 && state.request_sha256 !== expected)
                    throw Error('服务返回了其他输入或计算设置的任务');
                this.update(state.state === 'queued' ? '等待计算…' : '计算中…', state.progress);
                if (state.state === 'completed') {
                    if (!state.result)
                        throw Error('计算完成但没有结果数据');
                    if (state.result.execution?.request_sha256 !== expected)
                        throw Error('计算结果的请求身份不匹配');
                    return state.result;
                }
                if (state.state === 'failed')
                    throw Error(state.error?.message || '计算失败');
                if (state.state === 'cancelled')
                    return null;
                await new Promise<void>(resolve => setTimeout(resolve, 150));
            }
            return null;
        }
        catch (e) {
            if (!current())
                return null;
            throw e;
        }
        finally {
            if (token === this.generation) {
                this.abort = null;
                this.jobId = null;
                this.busy = false;
            }
        }
    }
}
