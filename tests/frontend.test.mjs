import assert from 'node:assert/strict';
import {createRequire} from 'node:module';import {readFileSync} from 'node:fs';
import {TaskStore} from '../artifacts/frontend/frontend/task-store.js';
import {DocumentFiles} from '../artifacts/frontend/frontend/document-files.js';
import {DocumentStore,singleProject,validateProject} from '../artifacts/frontend/frontend/document-store.js';
import {ResultStore} from '../artifacts/frontend/frontend/result-store.js';
import {SelectionStore} from '../artifacts/frontend/frontend/selection-store.js';
import {CommandController} from '../artifacts/frontend/frontend/commands.js';
import {clone,modelIdentity,geometryIdentity,blankModel} from '../artifacts/frontend/frontend/physical-model.js';
import {fieldAngles,setFieldAngle,fieldLabel,changeFieldType} from '../artifacts/frontend/frontend/field-labels.js';
import {initialProjection} from '../artifacts/frontend/frontend/view-state.js';
import {modelDetectors,resolveDetectorId} from '../artifacts/frontend/frontend/detector-state.js';
import {changeSurfaceType,surfaceType,writeBinding,opticalBindings,extendedBindings,isReflectionGrating} from '../artifacts/frontend/frontend/property-bindings.js';
import {GeometryStore} from '../artifacts/frontend/frontend/geometry-store.js';
import {removeElement,duplicateElement,reorderElement,replaceElementType,cloneProjectModel,removeProjectModel} from '../artifacts/frontend/frontend/model-edits.js';
import {newElement} from '../artifacts/frontend/frontend/physical-model.js';
import {readProject} from '../artifacts/frontend/frontend/project-loader.js';
import {AnalysisView} from '../artifacts/frontend/frontend/analysis-view.js';
globalThis.OPEExecution=createRequire(import.meta.url)('../execution-protocol.js');
const model=JSON.parse(readFileSync(new URL('../python_backend/examples/refractive_demo.json',import.meta.url)));
const native=JSON.parse(readFileSync(new URL('../python_backend/examples/sequential_singlet.json',import.meta.url)));
const hash=await globalThis.OPEExecution.digest(globalThis.OPEExecution.request('analyze',native,{}));
const result=x=>({...x,execution:{request_sha256:hash}}),tick=()=>new Promise(r=>setTimeout(r,0));
const deferred=()=>{let resolve;return {promise:new Promise(r=>resolve=r),resolve:v=>resolve(v)};};
let checks=0;
{
 const accepted=deferred(),deleted=[],s=new TaskStore(()=>{},async(path,init)=>{if(init?.method==='POST')return accepted.promise;if(init?.method==='DELETE'){deleted.push(path);return {};}});
 const running=s.run('analyze',native);await tick();s.cancel();accepted.resolve({id:'late',state:'queued'});assert.equal(await running,null);await tick();assert.deepEqual(deleted,['jobs/late']);assert.equal(s.busy,false);checks++;
}
{
 const old=deferred(),fresh=deferred();let count=0;const s=new TaskStore(()=>{},async(path,init)=>init?.method==='POST'?{id:++count===1?'old':'new',state:'queued'}:init?.method==='DELETE'?{}:path==='jobs/old'?old.promise:fresh.promise);
 const a=s.run('analyze',native);await tick();const b=s.run('analyze',native);await tick();old.resolve({id:'old',state:'completed',result:result({old:true})});assert.equal(await a,null);assert.equal(s.busy,true);fresh.resolve({id:'new',state:'completed',result:result({new:true})});assert.deepEqual(await b,result({new:true}));assert.equal(s.busy,false);checks++;
}
{
 const s=new TaskStore(()=>{},async(path,init)=>init?.method==='POST'?{id:'x',state:'queued'}:{id:'x',revision:99,state:'completed',result:{}});await assert.rejects(s.run('analyze',native),/输入版本/);assert.equal(s.busy,false);checks++;
}
{
 const wrong=await globalThis.OPEExecution.digest(globalThis.OPEExecution.request('compensate',native,{grid_size:9}));const s=new TaskStore(()=>{},async(path,init)=>init?.method==='POST'?{id:'x',state:'queued'}:{id:'x',state:'completed',result:{execution:{request_sha256:wrong}}});await assert.rejects(s.run('compensate',native,{grid_size:11}),/身份不匹配/);checks++;
}
{
 const values=new Map(),storage={getItem:k=>values.get(k)??null,setItem:(k,v)=>values.set(k,v),removeItem:k=>values.delete(k)};let s=new DocumentStore(singleProject(model),storage);
 s.transaction('valid name',m=>m.name='identified-valid');s.markValidated(modelIdentity(s.model));s.transaction('invalid draft',m=>m.elements[0].parameters.aperture.width_mm=-1);
 assert.equal(s.pending().project.models[0].elements[0].parameters.aperture.width_mm,-1);assert.equal(s.lastValid.models[0].name,'identified-valid');
 for(let i=0;i<4;i++){const pending=s.pending();s=new DocumentStore(singleProject(blankModel()),storage);s.load(pending.project,pending);assert.equal(s.lastValid.models[0].name,'identified-valid');assert.equal(s.pending().last_valid_project.models[0].name,'identified-valid');assert.equal(s.model.elements[0].parameters.aperture.width_mm,-1);}
 const text=JSON.stringify(s.snapshot());validateProject(JSON.parse(text));assert.equal(s.saved(s.revision-1),false);assert.equal(s.dirty,true);assert.equal(s.saved(s.revision),true);assert.equal(s.pending(),null);checks++;
}
{
 const s=new DocumentStore(singleProject(model),null),geometry=geometryIdentity(s.model),before=clone(s.model);assert.throws(()=>s.model.elements[0].position_mm[0]=12,TypeError);
 s.transaction('switch',m=>m.mode='nonsequential');assert.deepEqual(s.model.elements,before.elements);assert.deepEqual(s.model.illumination,before.illumination);assert.equal(geometryIdentity(s.model),geometry);assert.notEqual(modelIdentity(s.model),modelIdentity(before));s.undo();assert.deepEqual(s.model,before);s.redo();assert.equal(s.model.mode,'nonsequential');checks++;
}
{
 const cache=new ResultStore(),request=globalThis.OPEExecution.request('performance',model,{grid_size:17}),r={execution:{schema:'ope-execution-record-v1',state:'completed',request,request_sha256:await globalThis.OPEExecution.digest(request),canonicalization:'ope-binary64-tree-v1',backend:{name:'test',version:'test'}},value:123};cache.put('performance',model,{grid_size:17},r);assert.equal(cache.get('performance',model,{grid_size:17}).value,123);assert.equal(cache.get('performance',model,{grid_size:33}),null);assert.throws(()=>cache.get('performance',model,{grid_size:17}).value=0,TypeError);r.value=456;assert.equal(cache.get('performance',model,{grid_size:17}).value,123);assert.throws(()=>cache.put('performance',model,{grid_size:33},r),/不一致/);checks++;
}
{
 const s=new SelectionStore(),rows=[{id:'a',element_id:'lens'},{id:'b',element_id:'lens'}];s.cycle(['a','b'],rows);assert.equal(s.selected.surfaceId,'a');s.cycle(['a','b'],rows);assert.equal(s.selected.surfaceId,'b');s.reconcile(['lens'],rows.slice(0,1));assert.equal(s.selected.surfaceId,'a');checks++;
}
{
 const events=[],commands=new CommandController({select:id=>events.push(['select',id]),set:(k,v)=>events.push(['set',k,v]),mode:async m=>events.push(['mode',m]),run:async k=>events.push(['run',k]),add:k=>events.push(['add',k]),undo:()=>{},redo:()=>{},save:async()=>{},status:()=> 'ready'});
 await commands.execute('select front');await commands.execute('set A4=1e-8 enabled=false');await commands.execute('mode ns');await commands.execute('analysis mtf');assert.deepEqual(events,[['select','front'],['set','A4',1e-8],['set','enabled',false],['mode','nonsequential'],['run','mtf']]);assert.equal(await commands.execute('status'),'ready');await assert.rejects(commands.execute('nonsense'),/未知/);checks++;
}
{
 const m=clone(model),geometry=JSON.stringify(m.elements);changeFieldType(m,'angle');const f=m.illumination.fields[0];setFieldAngle(f,0,7);setFieldAngle(f,1,-12);const [x,y]=fieldAngles(f);assert.ok(Math.abs(x-7)<1e-12&&Math.abs(y+12)<1e-12);assert.match(fieldLabel(m,f.id),/7.*-12/);assert.equal(JSON.stringify(m.elements),geometry);checks++;
}
{
 const m=clone(model),element=m.elements[0],row={id:element.id,element_id:element.id,face:'surface'};changeSurfaceType(m,row,'transmission_grating');assert.equal(surfaceType(element,row),'transmission_grating');assert.equal(element.parameters.interaction.grating_mode,'transmission');assert.ok(Number.isFinite(element.parameters.interaction.diffraction_efficiency));changeSurfaceType(m,row,'reflection_grating');assert.equal(element.parameters.interaction.kind,'grating');checks++;
}
{
 const m=clone(model),a=m.elements[0],b=m.elements[1],row={id:a.id,element_id:a.id,face:'surface'};const binding=opticalBindings(a,row,m).find(b=>b.key==='medium_after');const old=a.parameters.interaction.medium_after;assert.equal(b.parameters.interaction.medium_before,old);writeBinding(m,a.id,binding,'ambient');assert.equal(b.parameters.interaction.medium_before,'ambient');checks++;
}
{
 assert.equal(initialProjection([[0,0,0],[100,0,0],[100,0,200]]),'XZ');assert.equal(initialProjection([[0,0,0],[0,0,200]]),'YZ');assert.equal(initialProjection([[0,0,0],[200,100,0]]),'XY');checks++;
}
{
 const m=clone(model),sensor=clone(m.elements.find(e=>e.parameters.interaction?.kind==='detector'));
 assert.ok(sensor);sensor.id='ccd';sensor.name='Shared line array';sensor.parameters.aperture.width_mm=25.6;sensor.parameters.aperture.height_mm=.5;sensor.parameters.detector={pixels_x:1024,pixels_y:1};
 const output={id:'output',name:'Main output',type:'detector',enabled:true,position_mm:[0,0,30],rotation_deg:[0,0,0],parameters:{width_mm:12,height_mm:8,pixels_x:1,pixels_y:1,absorb:true}};
 m.elements=[output,sensor];m.analysis.detector_id='ccd';const frozen=JSON.stringify(m);
 assert.equal(resolveDetectorId(m),'ccd');assert.equal(resolveDetectorId(m,'output'),'output');assert.equal(resolveDetectorId(m,'missing'),'ccd');
 assert.deepEqual(modelDetectors(m).map(d=>[d.id,d.width_mm,d.height_mm,d.pixels_x,d.pixels_y]),[['output',12,8,1,1],['ccd',25.6,.5,1024,1]]);assert.equal(JSON.stringify(m),frozen);
 sensor.enabled=false;assert.equal(resolveDetectorId(m,'ccd'),'output');assert.equal(modelDetectors(m).length,1);output.enabled=false;assert.equal(resolveDetectorId(m),'');
 sensor.enabled=true;m.analysis.detector_id='missing';assert.equal(resolveDetectorId(m),'ccd');checks++;
}
{
 const values=new Map(),storage={getItem:k=>values.get(k)??null,setItem:(k,v)=>values.set(k,v),removeItem:k=>values.delete(k)},s=new DocumentStore(singleProject(model),storage),events=[];
 s.subscribe=e=>events.push(e.kind);s.transaction('edit',m=>m.name='edited');assert.equal(s.dirty,true);s.undo();assert.equal(s.dirty,false);assert.equal(s.pending(),null);s.redo();assert.equal(s.dirty,true);
 const rev=s.revision;s.saved(rev);assert.equal(s.revision,rev);assert.equal(events.at(-1),'saved');s.undo();assert.equal(s.dirty,true);s.redo();assert.equal(s.dirty,false);
 s.transaction('unsaved',m=>m.name='another');s.load(singleProject(blankModel()));assert.equal(s.pending(),null);assert.equal(s.dirty,false);assert.equal(events.at(-1),'replace');checks++;
}
{
 const calls=[],g=new GeometryStore((m,signal)=>{const d=deferred();calls.push({m,signal,...d});return d.promise;});
 const old=g.request(model);assert.equal(g.request(model),old);assert.equal(calls.length,1);
 const nextModel=clone(model);nextModel.name='changed';const fresh=g.request(nextModel);assert.equal(calls[0].signal.aborted,true);
 calls[1].resolve({model:nextModel});assert.deepEqual(await fresh,{model:nextModel});calls[0].resolve({model});assert.equal(await old,null);
 const copy=await g.request(nextModel);copy.model.name='unowned';assert.equal((await g.request(nextModel)).model.name,'changed');assert.equal(calls.length,2);checks++;
}
{
 const m=clone(model),id=m.elements[0].id,original=clone(m.elements);
 for(const operation of [m=>duplicateElement(m,id,'duplicate'),m=>removeElement(m,id),m=>reorderElement(m,id,1),m=>replaceElementType(m,id,'mirror')]){
  const state=clone(m);state.tracing.sequence=[{surface_id:id,interaction:'transmit'}];operation(state);assert.equal(state.tracing.sequence,undefined);
 }
 assert.deepEqual(m.elements,original);checks++;
}
{
 const m=clone(model),lens=newElement('lens','testlens');m.elements.unshift(lens);const s=new DocumentStore(singleProject(m),null),row={id:'testlens:front',element_id:'testlens',face:'front'};
 const before=surfaceType(s.model.elements[0],row,s.model);
 s.transaction('zero asphere',m=>changeSurfaceType(m,row,'refract_asphere'));assert.equal(surfaceType(s.model.elements[0],row,s.model),'refract_asphere');
 assert.equal(s.model.elements[0].parameters.a4_1,0);s.undo();assert.equal(surfaceType(s.model.elements[0],row,s.model),before);s.redo();
 const restored=new DocumentStore(JSON.parse(JSON.stringify(s.snapshot())),null);assert.equal(surfaceType(restored.model.elements[0],row,restored.model),'refract_asphere');
 restored.transaction('copy',m=>duplicateElement(m,'testlens','copy'));const copy=restored.model.elements.find(e=>e.id==='copy');assert.equal(surfaceType(copy,{...row,element_id:'copy'},restored.model),'refract_asphere');checks++;
}
{
 const p=singleProject(model),imported=[];
 const importer=async raw=>{imported.push(raw);return {model:clone(model)};};
 const copy=await readProject(p,importer);copy.models[0].name='independent';assert.equal(p.models[0].name,model.name);assert.equal(imported.length,0);
 await assert.rejects(readProject({models:[]},importer),/没有光学模型/);assert.equal(imported.length,0);
 const migrated=await readProject({models:[{id:'legacy-id',name:'legacy-name',data:{old:true},calculation_mode:'nonsequential'}]},importer);
 assert.equal(migrated.active_model_id,'legacy-id');assert.equal(migrated.models[0].name,'legacy-name');assert.equal(migrated.models[0].mode,'nonsequential');checks++;
}
{
 const s=new DocumentStore(singleProject(model),null);
 s.transaction('clone',(_,p)=>{cloneProjectModel(p);});
 assert.equal(s.project.models.length,2);assert.notEqual(s.project.active_model_id,model.id);
 s.transaction('remove',(_,p)=>removeProjectModel(p));
 assert.equal(s.project.models.length,1);assert.equal(s.project.active_model_id,model.id);
 assert.throws(()=>s.transaction('remove last',(_,p)=>removeProjectModel(p)),/至少保留/);
 s.undo();assert.equal(s.project.models.length,2);checks++;
}
{
 const log=[];
 const c=new CommandController({
  select:id=>log.push(['select',id]),set:(k,v)=>log.push(['set',k,v]),mode:async m=>log.push(['mode',m]),
  run:async k=>log.push(['run',k]),add:k=>log.push(['add',k]),undo:()=>{},redo:()=>{},save:async()=>{},status:()=>'ok',
  duplicate:()=>log.push(['duplicate']),remove:()=>log.push(['remove']),littrow:async()=>{log.push(['littrow']);return 'aligned';},
  hints:()=>({ids:['front','echelle'],keys:['R','grooves_mm','te_efficiency'],analyses:['spot','amplitudes'],types:['grating','prism']}),
 });
 assert.equal(c.complete('sel'),'select ');
 assert.equal(c.complete('select ech'),'select echelle');
 assert.equal(c.complete('set te_'),'set te_efficiency=');
 assert.equal(c.complete('analysis amp'),'analysis amplitudes');
 await c.execute('duplicate');await c.execute('delete');assert.equal(await c.execute('littrow'),'aligned');
 assert.deepEqual(log,[['duplicate'],['remove'],['littrow']]);checks++;
}
{
 const m=clone(model),element=m.elements[0],row={id:element.id,element_id:element.id,face:'surface'};
 changeSurfaceType(m,row,'reflection_grating');
 assert.equal(isReflectionGrating(m.elements[0]),true);
 let ext=extendedBindings(m.elements[0],row,m);
 const cg=ext.find(b=>b.key==='coherent_grating');assert.ok(cg);assert.equal(ext.some(b=>b.key==='te_efficiency'),false);
 writeBinding(m,element.id,cg,true);
 ext=extendedBindings(m.elements[0],row,m);
 assert.equal(ext.some(b=>b.key==='te_efficiency'),true);assert.equal(ext.some(b=>b.key==='tm_phase_rad'),true);checks++;
}
{
 const sample=clone(model);sample.illumination.field_type='angle';sample.illumination.kind='finite';
 sample.illumination.fields=[{id:'auto',pupil_aiming:'stop',tilt_deg:[-1,0],offset_mm:[0,-1,0],weight:1},
                             {id:'manual',pupil_aiming:'manual',tilt_deg:[0,0],offset_mm:[1,2,3],weight:1}];
 const store=new DocumentStore(singleProject(sample),null), writes=[], notes=[];
 const oldWindow=globalThis.window;
 globalThis.window={showSaveFilePicker:async()=>({name:'test.json',createWritable:async()=>({
     write:async data=>writes.push(JSON.parse(data)),close:async()=>{}})})};
 let start,finish;
 const pending=()=>new Promise(resolve=>{start=resolve});
 let ready=pending();
 const files=new DocumentFiles(()=>store,note=>notes.push(note),async m=>{
     start();await new Promise(resolve=>{finish=resolve});
     m=clone(m);m.illumination.fields[0].offset_mm=[0,-2,0];
     m.illumination.fields[1].offset_mm=[9,9,9];return {model:m};
 });
 const save=files.save();await ready;finish();assert.equal(await save,true);
 assert.deepEqual(writes[0].models[0].illumination.fields.map(f=>f.offset_mm),[[0,-2,0],[1,2,3]]);
 ready=pending();const stale=files.save();await ready;store.transaction('edit while solving',m=>m.illumination.fields[0].tilt_deg[0]=-2);finish();
 assert.equal(await stale,false);assert.equal(writes.length,1);assert.equal(store.dirty,true);assert.match(notes.at(-1),/工程已更改/);
 if(oldWindow===undefined)delete globalThis.window;else globalThis.window=oldWindow;
 checks++;
}
{
 // AnalysisView must default GUI compensation to PyTorch-free direct-newton,
 // render zernike_sag / bidirectional / missing-field payloads without crashing, and align apply button with write-back preconditions
 const makeEl=(tag)=>{
  const el={tagName:tag.toUpperCase(),className:'',textContent:'',value:'',checked:false,children:[],style:{},dataset:{},attrs:{},listeners:{},
   parentElement:{scrollTop:0},
   setAttribute(k,v){this.attrs[k]=String(v);},
   getAttribute(k){return this.attrs[k]??null;},
   hasAttribute(k){return Object.prototype.hasOwnProperty.call(this.attrs,k);},
   add(opt){this.children.push(opt);},
   append(...items){for(const it of items)if(it!=null)this.children.push(typeof it==='string'?{textContent:it,children:[]}:it);},
   replaceChildren(...items){this.children=[];this.append(...items);},
   addEventListener(ev,fn){this.listeners[ev]=fn;},
   querySelector(){return null;},
   querySelectorAll(){return [];},
  };
  return el;
 };
 const collectText=(el)=>((el.textContent||'')+' '+(el.children||[]).map(collectText).join(' ')).trim();
 const findButtons=(el)=>{const out=[];if(el?.tagName==='BUTTON')out.push(el);for(const c of el?.children||[])out.push(...findButtons(c));return out;};
 const oldDoc=globalThis.document, oldInput=globalThis.HTMLInputElement, oldOpt=globalThis.Option;
 globalThis.document={createElement:makeEl,createElementNS:(_,t)=>makeEl(t)};
 globalThis.HTMLInputElement=class {};
 globalThis.Option=class { constructor(text,value){this.textContent=text;this.value=value;this.children=[];} };
 try{
  const host=makeEl('div'), optHost=makeEl('div');
  let applied=0;
  const view=new AnalysisView(host,optHost,{edit:(_,fn)=>fn(m),run:()=>{},route:()=>{},applyPhase:()=>{applied++;}});
  const m=clone(model);
  view.kind='compensation';
  // 0) Default GUI compensation method must be PyTorch-free direct-newton
  assert.equal(view.options(m,'compensate').method,'direct-newton');
  const blank={trace:null,performance:null,scan:null,wave:null,compensation:null};
  const findControl=(el,key)=>el.dataset?.option===key?el:(el.children||[]).map(c=>findControl(c,key)).find(Boolean);
  const change=(key,value)=>{const c=findControl(optHost,key);assert.ok(c,key);c.value=value;c.onchange();view.set(m,blank);};
  m.illumination.kind='point';m.illumination.field_type='object_height';m.illumination.position=[0,0,0];
  m.illumination.fields=[{id:'f0',offset_mm:[0,0,0],weight:1},{id:'f1',name:'边缘',offset_mm:[0,23.4,0],weight:1}];
  view.actuatorSurfaces=[{id:'back',kind:'refract',label:'后表面'},{id:'plate',kind:'phase',label:'相位板'}];
  view.set(m,blank);
  assert.equal(findControl(optHost,'pupil_scope').value,'illuminated');
  assert.equal(findControl(optHost,'zernike_terms').value,'16');
  change('actuator','zernike_sag');
  assert.equal(findControl(optHost,'surface_id').value,'back');
  change('method','bidirectional');
  assert.equal(findControl(optHost,'actuator').value,'phase');
  assert.match(collectText(findControl(optHost,'field_index')),/23.4 mm/);
  change('field_index','1');change('surface_id','plate');change('pupil_scope','full');
  assert.equal(view.options(m,'compensate').field_index,1);
  assert.equal(view.options(m,'compensate').surface_id,'plate');
  assert.equal(view.options(m,'compensate').pupil_scope,'full');
  // 1) Freeform zernike_sag unified payload + clickable write-back button
  view.set(m,{trace:null,performance:null,scan:null,wave:null,compensation:{
   schema_version:'ope-compensation-v1',method:'direct-newton',backend:'numpy-cpu-float64',
   actuator:{mode:'zernike_sag',surface_id:'L1_front',zernike_terms:9,zernike_indexing:'fringe'},
   coeff_nm:Array(9).fill(0),objective_before_nm2:100,objective_after_nm2:4,gradient_max:1e-7,
   converged:true,convergence:{converged:true,reason:'fixed_point_tolerance',last_step_nm:1e-8},
   optimizer:{iterations:3,iteration_limit:35,termination:'fixed_point_tolerance'},
   fields:[{field_id:m.illumination.fields[0].id,before_rms_nm:10,after_rms_nm:2}],
   held_out:[],compensated_model:clone(m),
  }});
  const txt1=collectText(host);
  assert.match(txt1,/自由曲面面形/);assert.match(txt1,/L1_front/);assert.match(txt1,/将补偿面形写入模型/);
  const btns1=findButtons(host);assert.equal(btns1.length,1);btns1[0].onclick?.();btns1[0].listeners.click?.();assert.equal(applied,1);
  // 2) Bidirectional payload
  view.set(m,{trace:null,performance:null,scan:null,wave:null,compensation:{
   schema_version:'ope-compensation-v1',method:'bidirectional',backend:'numpy-cpu-float64',
   actuator:{mode:'phase',surface_id:'compensation_phase',zernike_terms:16,zernike_indexing:'fringe'},
   coeff_nm:Array(16).fill(0),objective_before_nm2:100,objective_after_nm2:0.01,gradient_max:1e-9,
   converged:true,convergence:{converged:true,reason:'exact_bidirectional_fermat'},
   optimizer:{iterations:1,iteration_limit:1,termination:'exact_bidirectional_fermat'},
   bidirectional_metrics:{field_id:m.illumination.fields[0].id,max_backward_aim_error_mm:1e-12,basis_projection_rms_nm:0.05,snell_gradient_rms_rad:1e-9},
   fields:[{field_id:m.illumination.fields[0].id,before_rms_nm:10,after_rms_nm:0.1}],
   held_out:[],compensated_model:clone(m),
  }});
  const txt2=collectText(host);
  assert.match(txt2,/双向追迹/);assert.match(txt2,/将补偿相位写入模型/);
  // 3) Defensive legacy & partial payloads (missing convergence, optimizer, fields, coeff_nm, or phase_insert_index)
  view.set(m,{trace:null,performance:null,scan:null,wave:null,compensation:{
   schema_version:'ope-compensation-v1',method:'direct-newton',backend:'numpy-cpu-float64',
   actuator:{mode:'phase',surface_id:'compensation_phase'},
   objective_before_nm2:50,objective_after_nm2:10,gradient_max:0.01,
   converged:false,phase_surface:{id:'compensation_phase',origin_mm:[0,0,10],aperture:{shape:'circle',width_mm:10,height_mm:10}},
  }});
  const txt3=collectText(host);
  assert.match(txt3,/未达到/);
  // phase_surface without phase_insert_index or compensated_model must NOT render an un-applicable button
  assert.equal(findButtons(host).length,0);
  checks++;
 }finally{
  if(oldDoc===undefined)delete globalThis.document;else globalThis.document=oldDoc;
  if(oldInput===undefined)delete globalThis.HTMLInputElement;else globalThis.HTMLInputElement=oldInput;
  if(oldOpt===undefined)delete globalThis.Option;else globalThis.Option=oldOpt;
 }
}
console.log(JSON.stringify({status:'PASS',cases:checks,scope:'task races; immutable documents; saved baseline and replacement; repeated invalid draft recovery; geometry deduplication and stale responses; shared selection; physical editing and route invalidation; persisted zero-coefficient type choices; validated file import; multi-model cloning; coherent grating bindings; wavefront & bidirectional AnalysisView rendering; commands and completion'}));
