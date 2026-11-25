/* Compatibility server launcher. Python serves all routes and calculations. */
'use strict';
const {spawn}=require('node:child_process'),{runtime}=require('./python-client.cjs');
function createOpticsServer({timeoutMs=300000}={}){
 let child=null,url=null,exited=false;
 return {
  listen(port=8765){return new Promise((resolve,reject)=>{
   if(child){reject(Error('Server already started'));return;}
   const {python,env}=runtime();child=spawn(python,['-B','-u','-m','ope_optics','serve','--app-root',__dirname,'--port',String(port),'--timeout-ms',String(timeoutMs)],{cwd:__dirname,env,windowsHide:true,stdio:['ignore','pipe','pipe']});
   let text='',diagnostic='';const timer=setTimeout(()=>{child.kill();reject(Error('Python server startup timeout'));},15000);
   child.stdout.on('data',b=>{text+=b;const at=text.indexOf('\n');if(at>=0){try{const info=JSON.parse(text.slice(0,at));url=info.url.replace(/\/$/,'');clearTimeout(timer);resolve({url,port:Number(new URL(url).port),host:'127.0.0.1'});}catch(e){clearTimeout(timer);reject(e);}}});
   child.stderr.on('data',b=>diagnostic=(diagnostic+b).slice(-4000));child.on('error',e=>{clearTimeout(timer);reject(e);});child.on('exit',code=>{exited=true;clearTimeout(timer);if(!url)reject(Error('Python server failed: '+diagnostic));});
  });},
  async close(){if(!child||exited)return;if(url){try{await fetch(url+'/api/v1/jobs',{method:'DELETE',signal:AbortSignal.timeout(5000)});}catch{}}const done=new Promise(resolve=>child.once('exit',resolve));child.kill();await done;}
 };
}
module.exports={createOpticsServer};
