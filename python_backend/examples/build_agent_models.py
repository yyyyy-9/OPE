"""Build two small editable models from physical definitions and shared defaults.

Run with the same interpreter as optics.cmd:
    python python_backend/examples/build_agent_models.py --out-dir output/models
No optical solver formulas or GUI state are defined here.
"""
import argparse
import copy
import json
from pathlib import Path
from ope_optics.conventions import UNITS, INTERFACE_DEFAULTS
from ope_optics.scene import CATALOG, DEFAULTS
from ope_optics.optical_model import normalize
from ope_optics.api_cli import write


def base(name,mode):
    return dict(schema='ope-optical-model-v1',id=name,name=name,units=copy.deepcopy(UNITS),mode=mode,
        environment=dict(medium_id='ambient'),media=dict(ambient=dict(name='空气示意 n=1',model='constant',index=1.)),
        illumination=copy.deepcopy(CATALOG['source_defaults']),elements=[],
        tracing=copy.deepcopy(CATALOG['trace_defaults']),analysis={},metadata=dict(purpose='CLI modeling tutorial; educational parameters, not a manufactured lens prescription'))


def component(ident,typ,position,rotation=None,**params):
    return dict(id=ident,name=ident,type=typ,enabled=True,position_mm=position,
                rotation_deg=rotation or [0.,0.,0.],parameters={**copy.deepcopy(DEFAULTS[typ]),**params})


def interface(ident,z,kind,diameter,before='ambient',after='ambient',radius=0.):
    p=copy.deepcopy(INTERFACE_DEFAULTS)
    p['geometry']['radius_mm']=radius
    p['aperture'].update(width_mm=diameter,height_mm=diameter)
    p['interaction'].update(kind=kind,medium_before=before,medium_after=after)
    return dict(id=ident,name=ident,type='interface',enabled=True,position_mm=[0.,0.,z],rotation_deg=[0.,0.,0.],parameters=p)


def singlet():
    m=base('agent_singlet','sequential')
    m['media']['glass']=dict(name='常数玻璃 n=1.5 @550 nm',model='constant',index=1.5)
    m['illumination'].update(kind='point',field_type='object_height',sampling='hexapolar',rings=6,cone_half_angle_rad=.04,
        lambda_nm=550.,wavelengths_nm=[550.],wavelength_weights=[1.],
        fields=[dict(id='axis',name='轴上物点',offset_mm=[0.,0.,0.],tilt_deg=[0.,0.],weight=1.),
                dict(id='height_2mm',name='Y物高2 mm',offset_mm=[0.,2.,0.],tilt_deg=[0.,0.],weight=1.)])
    m['elements']=[interface('STOP',140.,'stop',10.),
        interface('L1_front',150.,'refract',25.,after='glass',radius=75.),
        interface('L1_back',155.,'refract',25.,before='glass',radius=-75.),
        interface('CCD',300.,'detector',20.)]
    m['analysis'].update(stop_id='STOP',detector_id='CCD',object_z_mm=0.,object_cone_rad=.04)
    return normalize(m)


def splitter():
    m=base('agent_splitter','nonsequential')
    m['illumination'].update(width_mm=4.,height_mm=2.,samples_x=9,samples_y=7,lambda_nm=550.)
    m['elements']=[component('BS','splitter',[0.,0.,50.],[0.,-45.,0.],reflectance=.25,transmittance=.75),
        component('CCD_T','detector',[0.,0.,100.],width_mm=10.,height_mm=10.),
        component('CCD_R','detector',[50.,0.,50.],[0.,90.,0.],width_mm=10.,height_mm=10.)]
    m['analysis']['detector_id']='CCD_T'
    return normalize(m)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out-dir',type=Path,required=True);p.add_argument('--force',action='store_true');a=p.parse_args()
    models=[singlet(),splitter()]
    targets=[a.out_dir/(m['id']+'.json')for m in models]
    if not a.force and any(t.exists()for t in targets):p.error('Output exists; use --force or a new directory')
    for target,model in zip(targets,models):
        write(target,json.dumps(model,ensure_ascii=False,indent=2)+'\n',a.force)
        print(target)


if __name__=='__main__':main()
