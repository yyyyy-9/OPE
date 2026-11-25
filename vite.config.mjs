import {defineConfig} from 'vite';
const api=process.env.OPE_API_URL||'http://127.0.0.1:8765';
if(!/^http:\/\/(127\.0\.0\.1|localhost):\d+$/.test(api))throw Error('OPE_API_URL must be a loopback HTTP origin');
export default defineConfig({
 publicDir:false,
 server:{host:'127.0.0.1',port:5173,strictPort:true,proxy:{'/api':{target:api,changeOrigin:true,headers:{Origin:api}}}},
 build:{target:['chrome90','edge90'],outDir:'dist',emptyOutDir:true,
  rollupOptions:{input:'index.html'}
 }
});
