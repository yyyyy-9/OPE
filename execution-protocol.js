/* Request contract only: no optical solver formulas. Shared browser/Node boundary. */
(function(root,factory){if(typeof module==='object'&&module.exports)module.exports=factory(require('./python_backend/src/ope_optics/execution.schema.json'));else root.OPEExecution=factory(null);})(typeof globalThis==='undefined'?this:globalThis,function(initial){
 'use strict';let schema=initial;
 const clone=x=>JSON.parse(JSON.stringify(x));
 function validate(value,rule,path='$'){
  if(rule.$ref)rule=schema.$defs[rule.$ref.split('/').pop()];
  if(rule.const!==undefined&&value!==rule.const)throw Error(path+': unexpected constant');
  if(rule.enum&&!rule.enum.includes(value))throw Error(path+': unsupported value');
  const t=rule.type;
  if(t==='object'){
   if(!value||typeof value!=='object'||Array.isArray(value))throw Error(path+': expected object');
   for(const k of rule.required||[])if(!Object.prototype.hasOwnProperty.call(value,k))throw Error(path+': missing '+k);
   for(const k of Object.keys(value)){const r=rule.properties?.[k];if(r)validate(value[k],r,path+'.'+k);else if(rule.additionalProperties===false)throw Error(path+': unknown '+k);}
  }else if(t==='array'){
   if(!Array.isArray(value)||value.length<(rule.minItems??0)||value.length>(rule.maxItems??Infinity))throw Error(path+': invalid array');
   if(rule.items)value.forEach((v,i)=>validate(v,rule.items,path+'['+i+']'));
  }else if(t==='number'||t==='integer'){
   if(typeof value!=='number'||!Number.isFinite(value)||(t==='integer'&&!Number.isInteger(value))||value<(rule.minimum??-Infinity)||value>(rule.maximum??Infinity)||(rule.exclusiveMinimum!==undefined&&value<=rule.exclusiveMinimum)||(rule.multipleOf&&((value-(rule['x-offset']||0))%rule.multipleOf)!==0))throw Error(path+': invalid number');
  }else if(t==='boolean'&&typeof value!=='boolean')throw Error(path+': expected boolean');
  else if(t==='string'&&(typeof value!=='string'||value.length<(rule.minLength||0)))throw Error(path+': invalid string');
 }
 function options(op,raw={}){
  if(!schema?.['x-operations'][op])throw Error('Unknown operation');
  const rule=schema.$defs[schema['x-operations'][op]];validate(raw,rule,'options');const out=clone(raw);
  for(const [k,v]of Object.entries(rule.properties))if((raw.basis!=='legacy8'||rule['x-legacy-options']?.includes(k))&&out[k]===undefined&&v.default!==undefined)out[k]=clone(v.default);return out;
 }
 function request(op,document,raw={}){
  if(op==='performance'){
   const model=document?.schema==='ope-optical-project-v1'?document.models.find(m=>m.id===document.active_model_id):document;
   if(model?.schema==='ope-optical-model-v1')raw={...model.analysis?.performance_options,...raw};
  }
  const r={schema:'ope-execution-v1',operation:op,document:clone(document),options:options(op,raw)};validate(r,schema);return r;}
 // Typed canonical tree: binary64 numbers avoid Python/JS decimal-format differences.
 function canonical(value){
  if(value===null)return ['null'];if(typeof value==='boolean')return ['boolean',value];
  if(typeof value==='number'){if(!Number.isFinite(value))throw Error('Non-finite identity input');const b=new ArrayBuffer(8),d=new DataView(b);d.setFloat64(0,value===0?0:value,false);return ['number',Array.from(new Uint8Array(b),v=>v.toString(16).padStart(2,'0')).join('')];}
  if(typeof value==='string'){if(/[\uD800-\uDFFF]/u.test(value.replace(/[\uD800-\uDBFF][\uDC00-\uDFFF]/g,'')))throw Error('Unpaired surrogate');return ['string',value];}
  if(Array.isArray(value))return ['array',value.map(canonical)];
  if(value&&typeof value==='object'){const compare=(a,b)=>{const x=Array.from(a,c=>c.codePointAt(0)),y=Array.from(b,c=>c.codePointAt(0));for(let i=0;i<Math.min(x.length,y.length);i++)if(x[i]!==y[i])return x[i]-y[i];return x.length-y.length;};return ['object',Object.keys(value).sort(compare).map(k=>[canonical(k)[1],canonical(value[k])])];}
  throw Error('Identity requires JSON values');
 }
 const key=value=>JSON.stringify(canonical(value));
 async function digest(value){const s=key(value);if(typeof module==='object'&&module.exports)return require('node:crypto').createHash('sha256').update(s,'utf8').digest('hex');const b=await crypto.subtle.digest('SHA-256',new TextEncoder().encode(s));return Array.from(new Uint8Array(b),x=>x.toString(16).padStart(2,'0')).join('');}
 return {configure:s=>{schema=s;},validate:(x,name)=>validate(x,name?schema.$defs[name]:schema),options,request,key,digest,canonicalization:'ope-binary64-tree-v1'};
});
