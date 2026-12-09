/** Extended source editor. The optical model stores distributions; the trace supplies measured moments. */
import { node, select, scalarInput, field, button } from './ui-elements.js';
import { object, type OpticalModel, type JsonObject, type JsonValue } from './physical-model.js';

type Edit = (label:string, update:(model:OpticalModel)=>void)=>void;
type TableKind = 'table' | 'rays';
const columns = { table:['ax_mrad','ay_mrad','weight'], rays:['x_mm','y_mm','ax_mrad','ay_mrad','weight'] };
const spatialChoices = {uniform:'均匀', gaussian:'高斯', super_gaussian:'超高斯',map:'实测截面强度图（JSON）'};
const angularChoices = {uniform:'均匀投影角', gaussian:'高斯投影角', cone:'均匀立体角圆锥', lambertian:'朗伯圆锥', table:'离散角度表（CSV）', rays:'联合光线表（CSV）'};
const sampleChoices = {grid:'规则网格',sobol:'Sobol 低差异序列',random:'伪随机'};
const widthLabels:Record<string,string> = {full:'全角',half:'半角',fwhm:'强度半高全宽',sigma:'标准差 σ',full_1e2:'强度 1/e² 全宽'};
const isCone = (a:string)=>a==='cone'||a==='lambertian';
const isTable = (a:string):a is TableKind=>a==='table'||a==='rays';
function widths(a:string) {return a==='gaussian' ? ['fwhm','sigma','full_1e2'] : ['full','half'];}
function axisControl(label:string, value:number, set:(v:number)=>void, lo:number, hi:number, integer=false) {
    return field(label,scalarInput(value,'number',v=>{
        const n=Number(v);
        if(n<lo||n>hi||(integer&&!Number.isInteger(n))) throw Error('请输入范围内的'+(integer?'整数':'数值')+'（'+lo+' 至 '+hi+'）。');
        set(n);
    }));
}
const positive = (v:JsonValue) => {const n=Number(v); if(n<=0) throw Error('数值须大于零'); return n;};
export function parseSourceCSV(text:string,kind:TableKind):number[][] {
    const lines=text.replace(/^\uFEFF/,'').split(/\r?\n/);
    const rows:number[][]=[];let started=false,hasPower=false;
    for(let i=0;i<lines.length;i++) {
        const line=lines[i].trim(); if(!line) continue;
        const cols=line.split(',').map(s=>s.trim());
        if(!started && cols.join(',').toLowerCase()===columns[kind].join(',')) {started=true;continue;}
        started=true;
        const row=cols.map(Number);
        if(row.length!==columns[kind].length || cols.some(c=>!c) || row.some(n=>!Number.isFinite(n)))
            throw Error('第 '+(i+1)+' 行需为 '+columns[kind].join(', ')+'。');
        if(row[row.length-1]<0 || row.slice(-3,-1).some(a=>Math.abs(a)>=Math.PI*500)) throw Error('第 '+(i+1)+' 行的权重须非负，方向须在发射面前半空间。');
        if(row[row.length-1]>0)hasPower=true;
        rows.push(row);
        if(rows.length>100000)throw Error('光源表最多支持 100000 行。');
    }
    if(!hasPower)throw Error('至少一行须有正功率权重。');
    return rows;
}
export function parseIntensityMap(text:string):JsonObject {
    let raw;
    try{raw=JSON.parse(text.replace(/^\uFEFF/,''));}catch{throw Error('需要含 x_mm、y_mm 和 values 的 JSON 对象。');}
    const m=object(raw), axes=[m.x_mm,m.y_mm];
    for(const a of axes)if(!Array.isArray(a)||a.length<2||!a.every((v,i)=>typeof v==='number'&&Number.isFinite(v)&&(!i||v>Number(a[i-1]))))
        throw Error('x_mm、y_mm 各需至少两个严格递增的有限坐标。');
    const x=m.x_mm as number[],y=m.y_mm as number[];
    if(!Array.isArray(m.values)||m.values.length!==y.length||!m.values.every(r=>Array.isArray(r)&&r.length===x.length&&r.every(v=>typeof v==='number'&&Number.isFinite(v)&&v>=0)))
        throw Error('values 的每行对应一个 Y 坐标，每列对应一个 X 坐标，强度值须有限且非负。');
    if(!m.values.some(r=>(r as number[]).some(v=>v>0)))throw Error('强度图至少需要一个正值。');
    return {x_mm:x,y_mm:y,values:m.values};
}

/** A failed or cancelled import leaves the previous source intact. */
function sourceFile<T>(name:string,accept:string,decode:(text:string)=>T,apply:(value:T)=>void,host:HTMLElement,status:HTMLElement) {
    const input=node('input');input.type='file';input.accept=accept;input.hidden=true;input.setAttribute('aria-label',name);
    input.onchange=async()=>{
        const f=input.files?.[0];if(!f)return;
        try{
            if(f.size>32*1024*1024)throw Error('请导入 32 MB 以内的数据文件。');
            const data=decode(await f.text());
            if(host.isConnected)apply(data);
        }catch(e){status.hidden=false;status.textContent=(e as Error).message;}
    };
    host.append(input);
    return ()=>{input.value='';input.click();};
}

export function setSourceLaw(s:JsonObject,law:string,rows?:number[][]) {
    const ext=object(s.extended);
    if(isTable(law)&&!rows?.length)throw Error('请先载入光源数据表。');
    if(law==='rays'&&rows) {
        const a=Number(s.width_mm)/2, b=Number(s.shape==='circle'?s.width_mm:s.height_mm)/2;
        rows.forEach(([x,y],i)=>{
            if(s.shape==='rectangle'?Math.abs(x)>a+1e-10||Math.abs(y)>b+1e-10:(x/a)**2+(y/b)**2>1+1e-10)
                throw Error('光线数据第 '+(i+1)+' 行位于定义的源口径外。');
        });
    }
    if(law!=='table')delete ext.table;
    if(law!=='rays')delete ext.rays;
    if(isTable(law)) { ext[law]=rows!; if(law==='rays') {ext.sampler='grid';ext.spatial='uniform';delete ext.intensity_map;} }
    if(isCone(law))s.divergence_y_mrad=s.divergence_x_mrad;
    const allowed=widths(law);
    if(!allowed.includes(String(ext.width)))ext.width=allowed[0];
    ext.angular=law;
}
export function renderExtendedSource(body:HTMLElement,model:OpticalModel,edit:Edit) {
    const s=model.illumination, ext=s.extended?object(s.extended):undefined;

    const switcher=select(ext?'extended':'basic',{basic:s.kind==='point'?'基础点光源':'基础光源',extended:'有限扩展光源'},v=>{
        if(v==='basic' && !window.confirm('移除本模型的扩展光源配置？可撤销此次更改。')) {switcher.value='extended';return;}
        edit('光源模型',m=>{if(v==='basic')delete m.illumination.extended;else {
            if(m.illumination.kind==='point')m.illumination.field_type??='object_height';
            m.illumination.kind='finite';m.illumination.sampling='grid';
            m.illumination.extended={spatial:'uniform',angular:'uniform',width:'full',sampler:'grid'};
        }});
    });
    body.append(field('光源模型',switcher));
    if(!ext)return;
    const set=(k:string,v:JsonValue)=>edit('扩展光源参数',m=>object(m.illumination.extended)[k]=v);
    const law=String(ext.angular||'uniform'), space=String(ext.spatial||'uniform'), sampler=String(ext.sampler||'grid');
    const pair=(key:string,fallback:number[],labels:string[],integer=false)=>{
        const values=Array.isArray(ext[key])?ext[key] as number[]:fallback;
        const line=node('div','vector-fields');
        labels.forEach((label,i)=> line.append(field(label,scalarInput(values[i],'number',v=>{
            const n=positive(v);if(integer&&(!Number.isInteger(n)||n>512))throw Error('角采样数应为 1 至 512 的整数');
            const next=[...values];next[i]=n;set(key,next);
        }))));body.append(line);
    };
    const status=node('p','note');status.setAttribute('role','status');status.hidden=true;
    if(law!=='rays'){
        const loadMap=sourceFile('导入强度图 JSON','.json,application/json',parseIntensityMap,values=>edit('导入实测强度图',m=>{
            const e=object(m.illumination.extended); e.spatial='map';e.intensity_map=values;
        }),body,status);
        const dist=select(space,spatialChoices,v=>{
            if(v==='map'){dist.value=space;loadMap();return;}
            edit('截面分布',m=>{
                const e=object(m.illumination.extended);e.spatial=v;delete e.intensity_map;
                if(v!=='uniform')e.waist_mm??=[Number(s.width_mm)/2,Number(s.height_mm)/2];
            });
        });
        body.append(field('截面强度分布',dist));
        if(space==='map'){
            const map=object(ext.intensity_map);
            body.append(node('small','muted',`实测网格 ${(map.x_mm as number[]).length} × ${(map.y_mm as number[]).length}。图外强度为零。`),button('更换强度图',loadMap));
        }else if(space!=='uniform'){
            pair('waist_mm',[Number(s.width_mm)/2,Number(s.height_mm)/2],['X 半径 / mm','Y 半径 / mm']);
            body.append(node('small','muted','半径取强度降至中心 1/e² 处。'));
            if(space==='super_gaussian'){
                body.append(axisControl('超高斯阶数',Number(ext.order??2),v=>set('order',v),1,32,true));
                body.append(field('指数形式',select(ext.separable?'xy':'radial',{radial:'椭圆径向',xy:'X、Y 可分离'},v=>set('separable',v==='xy'))));
            }
        }
    }
    const imports=Object.fromEntries((['table','rays'] as const).map(k=>[k,sourceFile('导入'+(k==='table'?'角度表':'联合光线表')+' CSV','.csv,.txt,text/csv',text=>parseSourceCSV(text,k),
        rows=>edit('导入光源 CSV',m=>setSourceLaw(m.illumination,k,rows)),body,status)]));
    const load=(k:TableKind)=>imports[k]();
    const dist=select(law,angularChoices,v=>{
        if(isTable(v)&&v!==law){dist.value=law;load(v);}
        else edit('角分布',m=>setSourceLaw(m.illumination,v));
    });
    body.append(field('方向分布',dist),status);
    if(isTable(law)) {
        const rows=ext[law] as JsonValue[]|undefined;
        body.append(node('small','muted','已载入 '+(rows?.length??0)+' 行。列顺序为 '+columns[law].join(', ')),button('更换数据表',()=>load(law)));
    }else{
        body.append(field('角宽约定',select(String(ext.width??widths(law)[0]),Object.fromEntries(widths(law).map(k=>[k,widthLabels[k]])),v=>set('width',v))));
        const axis=node('div','vector-fields');
        for(const [i,key] of ['divergence_x_mrad','divergence_y_mrad'].entries()){
            if(isCone(law)&&i)continue;
            axis.append(axisControl((isCone(law)?'圆锥角宽':['X 角宽','Y 角宽'][i])+' / mrad',Number(s[key]),v=>edit('发散角',m=>{
                m.illumination[key]=v;if(isCone(law))m.illumination.divergence_y_mrad=v;
            }),0,1000));
        }
        body.append(axis);
        if(law==='gaussian')body.append(field('截断半宽 / σ',scalarInput(Number(ext.cutoff_sigma??4),'number',v=>{if(positive(v)>10)throw Error('截断值最大为 10 σ。');set('cutoff_sigma',v);})));
        pair('angle_samples',[9,9],isCone(law)?['极角取样数','方位取样数']:['X 角取样数','Y 角取样数'],true);
    }
    if(!isTable(law))body.append(node('small','muted','实测 CSV 可在“方向分布”中载入。角表列为 ax_mrad, ay_mrad, weight。联合光线表在角表前加 x_mm, y_mm。'));
    if(law!=='rays'){
        body.append(field('采样方式',select(sampler,sampleChoices,v=>set('sampler',v))));
        if(sampler!=='grid')body.append(axisControl('随机种子',Number(ext.seed??0),v=>set('seed',v),0,4294967295,true));
    }
    const absPower=ext.power_w!=null;
    body.append(field('功率标度',select(absPower?'w':'relative',{relative:'相对功率',w:'指定瓦数'},v=>edit('光源功率',m=>{
        const e=object(m.illumination.extended);if(v==='relative')delete e.power_w;else e.power_w=1;
    }))));
    if(absPower)body.append(field('总功率 / W',scalarInput(ext.power_w,'number',v=>set('power_w',positive(v)))));
    body.append(node('small','muted',law==='rays'||sampler!=='grid'?'当前设置适用于几何功率追迹。':'复场追迹中同一角模内叠加振幅，不同角模按权重累加功率。'));
}
