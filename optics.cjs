#!/usr/bin/env node
/* Compatibility launcher only. Optical calculations run in Python. */
'use strict';
const {spawn}=require('node:child_process'),{runtime}=require('./python-client.cjs');
const {python,env}=runtime();
const args=process.argv.slice(2);if(args[0]==='help')args[0]='--help';
const child=spawn(python,['-B','-m','ope_optics',...args],{stdio:'inherit',windowsHide:true,env});
child.on('error',e=>{process.stderr.write('Python 3.11+ with NumPy/SciPy is required. Run python_backend/cpu_setup.cmd or set OPE_PYTHON. '+e.message+'\n');process.exitCode=3;});
child.on('exit',(code,signal)=>{process.exitCode=code??(signal?130:3);});
process.on('SIGINT',()=>child.kill());process.on('SIGTERM',()=>child.kill());
