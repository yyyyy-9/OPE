/** Native handles are optional. Downloads retain compatibility with older Edge. */
interface Writable {
    write(data: string): Promise<void>;
    close(): Promise<void>;
}
export interface FileHandle {
    name: string;
    createWritable(): Promise<Writable>;
}
export function download(data: Blob | string, name: string, mime = 'application/json'): void { const blob = data instanceof Blob ? data : new Blob([data], { type: mime }); const url = URL.createObjectURL(blob), a = document.createElement('a'); a.href = url; a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(url), 3000); }
export async function saveNative(text: string | (() => Promise<string>), name: string, handle: FileHandle | null = null): Promise<FileHandle | null> {
    const picker = (window as unknown as {
        showSaveFilePicker?: (options: unknown) => Promise<FileHandle>;
    }).showSaveFilePicker;
    if (!handle && !picker)
        return null;
    const file = handle || await picker!({ suggestedName: name, types: [{ description: 'Optical project JSON', accept: { 'application/json': ['.json'] } }] });
    const content = typeof text === 'string' ? text : await text();
    const writable = await file.createWritable();
    await writable.write(content);
    await writable.close();
    return file;
}
export function svgBlob(svg: SVGSVGElement): Blob { const copy = svg.cloneNode(true) as SVGSVGElement; copy.setAttribute('xmlns', 'http://www.w3.org/2000/svg'); return new Blob([new XMLSerializer().serializeToString(copy)], { type: 'image/svg+xml;charset=utf-8' }); }
export async function imageBlob(element: HTMLCanvasElement | SVGSVGElement): Promise<Blob> {
    if (element instanceof HTMLCanvasElement)
        return new Promise((resolve, reject) => element.toBlob(b => b ? resolve(b) : reject(Error('无法导出图像')), 'image/png'));
    const blob = svgBlob(element), url = URL.createObjectURL(blob), image = new Image();
    try {
        await new Promise<void>((resolve, reject) => { image.onload = () => resolve(); image.onerror = () => reject(Error('无法生成图像')); image.src = url; });
        const canvas = document.createElement('canvas'), view = element.viewBox.baseVal;
        canvas.width = Math.max(1, view.width || element.clientWidth) * 2;
        canvas.height = Math.max(1, view.height || element.clientHeight) * 2;
        canvas.getContext('2d')!.drawImage(image, 0, 0, canvas.width, canvas.height);
        return await imageBlob(canvas);
    }
    finally {
        URL.revokeObjectURL(url);
    }
}
export async function copyImage(element: HTMLCanvasElement | SVGSVGElement): Promise<void> {
    const blob = await imageBlob(element);
    if (!navigator.clipboard?.write || typeof ClipboardItem === 'undefined')
        throw Error('此浏览器不支持图片复制，请使用图片导出');
    await navigator.clipboard.write([new ClipboardItem({ 'image/png': blob })]);
}
