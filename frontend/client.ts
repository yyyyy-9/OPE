import type { Envelope } from './contracts.js';
export async function api<T>(path: string, init: RequestInit = {}): Promise<T> {
    let response: Response;
    try {
        response = await fetch('/api/v1/' + path, init);
    }
    catch (e) {
        if ((e as Error).name === 'AbortError')
            throw e;
        throw Error('本地Python服务未连接。请重新运行“启动光路.vbs”，在环境选择窗口启动；当前编辑会保留为草稿。');
    }
    const body = await response.json() as Envelope<T>;
    if (!response.ok || !body.ok)
        throw Error(body.error?.message || '后端请求失败');
    return body.data;
}
