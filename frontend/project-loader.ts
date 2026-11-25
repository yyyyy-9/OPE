/** Convert supported file envelopes to one project, before touching live state. */
import { singleProject, validateProject, type OpticalProject } from './document-store.js';
import { clone, type ModelDescription, type OpticalModel, type Mode } from './physical-model.js';

export async function readProject(raw: unknown, importModel: (raw: unknown) => Promise<ModelDescription>): Promise<OpticalProject> {
    if (raw && typeof raw === 'object' && (raw as OpticalProject).schema === 'ope-optical-project-v1') {
        validateProject(raw);
        return clone(raw);
    }
    const legacy = raw as { models?: Array<{ id?: string; name?: string; data: unknown; calculation_mode?: Mode }> };
    if (Array.isArray(legacy?.models)) {
        if (!legacy.models.length) throw Error('工程没有光学模型');
        const models: OpticalModel[] = [];
        for (const old of legacy.models) {
            const d = await importModel(old.data);
            if (old.id) d.model.id = old.id;
            if (old.name) d.model.name = old.name;
            if (old.calculation_mode) d.model.mode = old.calculation_mode;
            models.push(d.model);
        }
        const project: OpticalProject = { schema: 'ope-optical-project-v1', name: '光学工程', models, active_model_id: models[0].id };
        validateProject(project);
        return project;
    }
    return singleProject((await importModel(raw)).model);
}
