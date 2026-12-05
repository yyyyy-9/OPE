import schema from '../python_backend/src/ope_optics/execution.schema.json' with { type: 'json' };
import physical from '../python_backend/src/ope_optics/model_contract.json' with { type: 'json' };
const sharedSchema = { ...schema, $defs: { ...schema.$defs, ...physical.$defs } };
export type Operation = keyof typeof schema['x-operations'];
export interface CompensateOptions {
    method: 'torch-lbfgs' | 'scipy-lbfgs' | 'direct-fermat' | 'direct-newton' | 'bidirectional';
    warm_start?: boolean;
    field_index?: number;
    max_iterations: number;
    grid_size: number;
    regularization: number;
}
export interface ExecutionRecord {
    schema: 'ope-execution-record-v1';
    state: 'completed';
    request: {
        schema: 'ope-execution-v1';
        operation: Operation;
        document: unknown;
        options: Record<string, unknown>;
    };
    request_sha256: string;
    canonicalization: string;
    backend: {
        name: string;
        version: string;
    };
    elapsed_s?: number;
}
interface Protocol {
    configure(s: unknown): void;
    validate(v: unknown, name?: string): void;
    options(op: Operation, o?: Record<string, unknown>): Record<string, unknown>;
    request(op: Operation, d: unknown, o?: Record<string, unknown>): ExecutionRecord['request'];
    key(v: unknown): string;
    digest(v: unknown): Promise<string>;
}
export function protocol(): Protocol {
    const p = (globalThis as unknown as {
        OPEExecution: Protocol;
    }).OPEExecution;
    if (!p)
        throw Error('计算契约未加载');
    p.configure(sharedSchema);
    return p;
}
export const effectiveOptions = (op: Operation, o?: Record<string, unknown>): Record<string, unknown> => protocol().options(op, o);
export const requestKey = (op: Operation, d: unknown, o?: Record<string, unknown>): string => protocol().key(protocol().request(op, d, o));
