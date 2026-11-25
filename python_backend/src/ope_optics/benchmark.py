"""CPU forward/gradient timing; bounded-memory exact batch accumulation."""
import csv,gc,json,os,platform,statistics,time
from pathlib import Path
import importlib.metadata as metadata
import numpy as np
from .models import Rays
from .core import trace
from .examples import pupil,bench_system


def benchmark(*,counts=(1000,10000,100000),surfaces=(20,50),repeats=3,chunk_size=10000,threads=1,progress=None):
    import torch
    if repeats<1 or chunk_size<1 or threads<1:raise ValueError('positive benchmark controls required')
    torch.set_num_threads(threads);rows=[]
    for faces in surfaces:
        system=bench_system(faces)
        for count in counts:
            xy=pupil(count,1.5)
            batches=[Rays.collimated(xy[i:i+chunk_size],(2.,-1.)) for i in range(0,count,chunk_size)]
            coeff=torch.tensor([0.,0.,25.,-8.,4.,3.,-2.,1.],dtype=torch.float64,requires_grad=True)

            def forward(backend):
                total=0.;start=time.perf_counter()
                with torch.no_grad():
                    for rays in batches:
                        values=coeff if backend=='torch' else coeff.detach().numpy()
                        out=trace(system,rays,backend=backend,overrides={'phase':{'phase_coeff_nm':values}})
                        if not bool(out.valid.all()):raise ValueError('benchmark ray was clipped')
                        total+=float(out.opl_mm.sum())
                return time.perf_counter()-start,total

            def gradient():
                coeff.grad=None;graph_time=0.;back_time=0.;total_loss=0.
                for rays in batches:
                    t=time.perf_counter()
                    out=trace(system,rays,backend='torch',overrides={'phase':{'phase_coeff_nm':coeff}})
                    # One global mean over ALL rays; chunk gradients accumulate exactly.
                    loss=((out.position_mm[:,:2].square().sum()*1e6)+out.opl_mm.sum()*.001)/count
                    graph_time+=time.perf_counter()-t;t=time.perf_counter()
                    loss.backward();back_time+=time.perf_counter()-t;total_loss+=float(loss.detach())
                if not bool(torch.isfinite(coeff.grad).all()) or float(coeff.grad.abs().max())==0:
                    raise ValueError('benchmark did not compute a finite nonzero gradient')
                return graph_time,back_time,total_loss,coeff.grad.detach().numpy().copy()

            forward('numpy');forward('torch');gradient() # excluded warm-up
            ns=[];ts=[];graphs=[];backs=[]
            for _ in range(repeats):
                gc.collect();n,ncheck=forward('numpy');t,tcheck=forward('torch');g,b,loss,grad=gradient()
                ns.append(n);ts.append(t);graphs.append(g);backs.append(b)
                if abs(ncheck-tcheck)>max(1e-8,abs(ncheck)*1e-12):raise ValueError('backend checksums differ')
            row={'rays':count,'surfaces':faces,'refractive_faces':faces-2,'phase_faces':1,'readout_faces':1,
                'chunk_size':min(count,chunk_size),'batches':len(batches),'repeats':repeats,'torch_threads':threads,
                'numpy_forward_s':statistics.median(ns),'torch_forward_s':statistics.median(ts),
                'torch_graph_forward_s':statistics.median(graphs),'torch_backward_s':statistics.median(backs),
                'torch_forward_backward_s':statistics.median([g+b for g,b in zip(graphs,backs)]),
                'raw_numpy_forward_s':ns,'raw_torch_forward_s':ts,'raw_graph_forward_s':graphs,'raw_backward_s':backs,
                'gradient_coeff_nm':grad.tolist(),'loss':loss,'received_rays':count}
            rows.append(row)
            if progress:progress(row)
    return {'schema_version':'ope-cpu-benchmark-v1','environment':{
        'python':platform.python_version(),'platform':platform.platform(),'processor':platform.processor(),
        'logical_cpus':os.cpu_count(),'numpy':np.__version__,'scipy':metadata.version('scipy'),
        'torch':torch.__version__,'torch_build_cuda':torch.version.cuda,'device':'cpu','dtype':'float64'},
        'timing':'median wall seconds; one excluded warm-up per case; no file IO or setup in timed regions',
        'gradient':'8 internal phase coefficients; exact all-ray batch gradient; fixed surviving topology',
        'geometry':'synthetic conic/even-asphere transmissive sequential system; not a measured lens prescription',
        'rows':rows}


def save_benchmark(report,folder):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    (folder/'cpu_benchmark.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    cols=['rays','surfaces','chunk_size','batches','numpy_forward_s','torch_forward_s','torch_graph_forward_s','torch_backward_s','torch_forward_backward_s']
    with (folder/'cpu_benchmark.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore');writer.writeheader();writer.writerows(report['rows'])
