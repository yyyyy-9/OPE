/* Async Node compatibility API. Every calculation is executed by Python. */
'use strict';
const fs=require('node:fs'),path=require('node:path'),{spawn,spawnSync}=require('node:child_process');
const root=__dirname;
function runtime(){
 let python=process.env.OPE_PYTHON||[path.join(root,'.venv-cpu/Scripts/python.exe'),path.join(root,'python_backend/.venv/Scripts/python.exe')].find(p=>fs.existsSync(p));
 if(!python&&process.platform==='win32'){
  const powershell=path.join(process.env.SystemRoot||'C:/Windows','System32/WindowsPowerShell/v1.0/powershell.exe');
  const selected=spawnSync(powershell,['-NoProfile','-ExecutionPolicy','Bypass','-File',path.join(root,'start-workbench.ps1'),'-NoBrowser','-PythonPathBase64'],{cwd:root,windowsHide:true,encoding:'utf8',timeout:120000});
  if(selected.error||selected.status!==0||!selected.stdout.trim())throw Error(selected.error?.message||selected.stderr||'No usable Python runtime; run python_backend/cpu_setup.cmd');
  python=Buffer.from(selected.stdout.trim(),'base64').toString('utf8');
 }
 python=python||'python';
 return {python,env:{...process.env,PYTHONUTF8:'1',PYTHONPATH:path.join(root,'python_backend/src'),OPE_APP_ROOT:root}};
}
function execute(operation,document,options={},hooks={}){
 return new Promise((resolve,reject)=>{
  const {python,env}=runtime(),payload=JSON.stringify({operation,document,options});
  if(Buffer.byteLength(payload)>32*1024*1024){reject(Error('Request exceeds 32 MiB'));return;}
  if(hooks.signal?.aborted){reject(Error('Cancelled'));return;}
  const child=spawn(python,['-B','-u','-m','ope_optics.worker'],{cwd:root,env,stdio:['pipe','pipe','pipe'],windowsHide:true});
  const chunks=[];let size=0,pending='',failure=null;
  const stop=message=>{failure=Error(message);child.kill();};
  const timeout=setTimeout(()=>stop('Calculation timeout'),hooks.timeoutMs??300000),cancel=()=>stop('Cancelled');hooks.signal?.addEventListener('abort',cancel,{once:true});
  child.stdout.on('data',b=>{size+=b.length;if(size>64*1024*1024)stop('Result exceeds 64 MiB; use display/hits/summary');else chunks.push(b);});
  child.stderr.on('data',b=>{pending=(pending+b).slice(-65536);let i;while((i=pending.indexOf('\n'))>=0){const line=pending.slice(0,i);pending=pending.slice(i+1);try{const v=JSON.parse(line);if(v.progress)hooks.onProgress?.(v.progress);}catch{}}});
  const cleanup=()=>{clearTimeout(timeout);hooks.signal?.removeEventListener('abort',cancel);};
  child.on('error',e=>{cleanup();reject(e);});
  child.on('close',code=>{cleanup();if(failure){reject(failure);return;}try{const envelope=JSON.parse(Buffer.concat(chunks));if(code||!envelope.ok)throw Error(envelope.error?.message||'Python worker failed');resolve(envelope.data);}catch(e){reject(e);}});
  child.stdin.on('error',()=>{});child.stdin.end(payload);
 });
}
const operations=Object.keys(JSON.parse(fs.readFileSync(path.join(root,'python_backend/src/ope_optics/execution.schema.json'),'utf8'))['x-operations']);
module.exports={execute,runtime,...Object.fromEntries(operations.map(op=>[op,(document,options,hooks)=>execute(op,document,options,hooks)]))};
