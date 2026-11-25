/** Receiver choices come from enabled model elements, never from result order. */
import { object, number, physicalContract, type OpticalModel } from './physical-model.js';
export interface DetectorChoice {
    id: string;
    name: string;
    width_mm: number;
    height_mm: number;
    pixels_x: number;
    pixels_y: number;
}
export function modelDetectors(model: OpticalModel): DetectorChoice[] {
    return model.elements.flatMap(element => {
        if (!element.enabled)
            return [];
        const p = element.parameters, isInterface = element.type === 'interface';
        if (element.type !== 'detector' && !(isInterface && object(p.interaction).kind === 'detector'))
            return [];
        const aperture = isInterface ? object(p.aperture) : p;
        const pixels = isInterface ? object(p.detector || physicalContract.defaults.interface.detector) : p;
        return [{ id: element.id, name: element.name, width_mm: number(aperture.width_mm), height_mm: number(aperture.height_mm),
                pixels_x: number(isInterface ? pixels.pixels_x : p.pixels_x), pixels_y: number(isInterface ? pixels.pixels_y : p.pixels_y) }];
    });
}
export function resolveDetectorId(model: OpticalModel, selected = '', choices = modelDetectors(model)): string {
    const enabled = (id: string) => choices.some(d => d.id === id);
    if (enabled(selected))
        return selected;
    const preferred = typeof model.analysis.detector_id === 'string' ? model.analysis.detector_id : '';
    return enabled(preferred) ? preferred : choices[0]?.id || '';
}
