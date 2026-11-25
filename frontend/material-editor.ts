/** Shared material records; optical surfaces reference their stable IDs. */
import { node, button, select, scalarInput, format } from './ui-elements.js';
import { physicalContract, clone, type OpticalModel, type ModelDescription, type JsonValue } from './physical-model.js';
type MaterialEdit = (label: string, action: (model: OpticalModel) => void) => void;
import { materialReferences, sourceWavelengths } from './material-spectrum.js';
export { materialReferences } from './material-spectrum.js';
export function renderMaterials(host: HTMLElement, model: OpticalModel, description: ModelDescription | null, edit: MaterialEdit): void {
    const scroll = host.scrollTop, references = materialReferences(model);
    const activeReferences = materialReferences(model, true), activeWaves = sourceWavelengths(model);
    host.replaceChildren();
    host.append(node('p', 'note', `${Object.keys(model.media).length} 种材料。表面通过材料名称引用同一条记录，修改后作用于所有引用处。`));
    const table = node('table', 'data-table materials-table'), head = node('thead'), labels = node('tr');
    for (const label of ['名称', '折射率模型', '折射率 n', '引用', '操作'])
        labels.append(node('th', '', label));
    head.append(labels);
    table.append(head);
    const body = node('tbody');
    for (const [id, medium] of Object.entries(model.media)) {
        const row = node('tr');
        row.dataset.material = id;
        const nameCell = node('td'), name = scalarInput(medium.name, 'text', value => edit('材料名称', m => { m.media[id].name = String(value); }));
        name.setAttribute('aria-label', medium.name + ' 名称');
        name.dataset.property = 'name';
        nameCell.append(name, node('small', 'muted material-id', id));
        const modelCell = node('td'), modelSelect = select(medium.model, physicalContract.materials, value => {
            const waves = [...new Set(activeWaves)].sort((a,b) => a-b);
            const current = description && JSON.stringify(description.model.media[id]) === JSON.stringify(medium);
            const sourceSamples = current ? description.medium_spectra?.[id] || [] : [];
            const samples = waves.map(wavelength_nm => medium.model === 'constant' ? { wavelength_nm, index:medium.index } :
                sourceSamples.find(p => Math.abs(p.wavelength_nm-wavelength_nm) < 1e-10));
            if (value === 'tabulated' && samples.some(p => !p)) {
                modelSelect.value = medium.model;
                modelSelect.setCustomValidity('请等待当前光谱的材料折射率计算完成。');
                modelSelect.reportValidity();
                return;
            }
            modelSelect.setCustomValidity('');
            edit('材料折射率模型', m => {
            const record = m.media[id];
            if (record.model === value) return;
            record.model = value as typeof medium.model;
            delete record.zemax_material;
            if (value === 'tabulated') {
                record.samples = samples.map(p => ({...p!}));
                record.index = record.samples.find(p => p.wavelength_nm === Number(m.illumination.lambda_nm))!.index;
            } else {
                delete record.samples;
            }
            });
        });
        modelSelect.dataset.property = 'model';
        modelSelect.setAttribute('aria-label', medium.name + ' 折射率模型');
        // The present environment contract supports a spatially constant background.
        if (id === model.environment.medium_id) {
            modelSelect.disabled = true;
            modelSelect.title = '环境介质采用常数折射率，可在右列修改 n。';
        }
        modelCell.append(modelSelect);
        const indexCell = node('td');
        if (medium.model === 'constant') {
            const index = scalarInput(medium.index, 'number', value => edit('材料折射率', m => { m.media[id].index = Number(value); delete m.media[id].zemax_material; }));
            index.dataset.property = 'index';
            index.setAttribute('aria-label', medium.name + ' 折射率 n');
            indexCell.append(index);
        }
        else if (medium.model === 'tabulated' && medium.samples) {
            for (const [i, sample] of medium.samples.entries()) {
                const label = node('label', '', `${sample.wavelength_nm} nm `);
                const input = scalarInput(sample.index, 'number', value => edit('材料色散数据', m => {
                    const record = m.media[id];
                    record.samples![i].index = Number(value);
                    if (sample.wavelength_nm === Number(m.illumination.lambda_nm)) record.index = Number(value);
                    delete record.zemax_material;
                }));
                const removeSample = button('×', () => edit('删除材料采样点', m => {
                    const record = m.media[id];
                    record.samples!.splice(i, 1);
                    delete record.zemax_material;
                }));
                const remaining = medium.samples.filter((_, k) => k !== i);
                removeSample.disabled = !remaining.length || Boolean(activeReferences[id] &&
                    activeWaves.some(w => w < remaining[0].wavelength_nm || w > remaining[remaining.length-1].wavelength_nm));
                removeSample.title = removeSample.disabled ? '保留当前有效光谱所需的材料范围' : '删除此折射率采样点';
                removeSample.setAttribute('aria-label', `删除 ${sample.wavelength_nm} nm 材料采样点`);
                label.append(input, removeSample);
                indexCell.append(label);
            }
            const waveInput = node('input'), indexInput = node('input');
            for (const [box, text] of [[waveInput, '波长 / nm'], [indexInput, '实测折射率 n']] as const) {
                box.type = 'number'; box.step = 'any'; box.placeholder = text; box.setAttribute('aria-label',text);
            }
            const addSample = button('＋ 色散点', () => {
                const wavelength_nm = waveInput.valueAsNumber, index = indexInput.valueAsNumber;
                waveInput.setCustomValidity(!Number.isFinite(wavelength_nm) || wavelength_nm <= 0 ? '需要正波长' :
                    medium.samples!.some(p => Math.abs(p.wavelength_nm-wavelength_nm) < 1e-10) ? '这个波长已有采样点' : '');
                indexInput.setCustomValidity(index > 0 && index <= 4 ? '' : '需要折射率 0 < n ≤ 4');
                if (!waveInput.reportValidity() || !indexInput.reportValidity()) return;
                edit('补充材料折射率', m => {
                    const record = m.media[id];
                    record.samples!.push({ wavelength_nm, index });
                    record.samples!.sort((a,b) => a.wavelength_nm-b.wavelength_nm);
                    delete record.zemax_material;
                });
            });
            indexCell.append(waveInput, indexInput, addSample);
        }
        else {
            const current = description && JSON.stringify(description.model.media[id]) === JSON.stringify(medium) && description.model.illumination.lambda_nm === model.illumination.lambda_nm;
            indexCell.append(node('span', '', current ? format(description!.medium_indices[id]) : '待计算'));
            indexCell.append(node('small', 'muted material-id', `λ₀ = ${format(Number(model.illumination.lambda_nm))} nm`));
        }
        const refs = node('td', '', String(references[id]));
        refs.dataset.materialReferences = '';
        const operations = node('td'), remove = button('删除', () => edit('删除未引用材料', m => {
            if (materialReferences(m)[id])
                throw Error('材料仍被光学模型引用，不能删除。');
            delete m.media[id];
        }));
        remove.disabled = references[id] !== 0;
        remove.title = remove.disabled ? '先移除全部材料引用后才能删除。' : '删除未引用材料';
        remove.dataset.deleteMaterial = id;
        operations.append(remove);
        row.append(nameCell, modelCell, indexCell, refs, operations);
        body.append(row);
    }
    table.append(body);
    host.append(table);
    const add = button('＋ 材料', () => edit('增加材料', m => {
        let i = 1;
        while (m.media['medium_' + i])
            i++;
        m.media['medium_' + i] = { ...clone(physicalContract.defaults.glass_medium), name: '材料 ' + i } as OpticalModel['media'][string];
    }));
    add.dataset.addMaterial = '';
    host.append(add);
    host.scrollTop = scroll;
}
